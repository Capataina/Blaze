# crates — the Rust workspace members

Blaze's own code: the planner, the adapter that wires it into Burn, the rig that exercises it, the stock arm it is measured against, and the simulator that replays the results. Nothing here is a fork of Burn — the Burn-side change is a patch applied to a vendored checkout, tracked as `patches/burn.patch`.

This file carries only what is invisible from inside any single crate: the boundaries between the five, the direction the dependencies point, and the workspace mechanics that make `cargo build` at the root do something other than what a stranger expects. Each crate's own `CLAUDE.md` owns its internals; the root `CLAUDE.md` owns every result number.

## The map

```
crates/
├─ CLAUDE.md         this file — the boundaries between the five, and the workspace mechanics
├─ blaze-core/       the planner: enumerate, measure, verify, select, guard, report.
│                    Zero dependencies — see its own CLAUDE.md
├─ blaze-burn/       the adapter, the only crate that knows both blaze-core and Burn.
│                    See its own CLAUDE.md
├─ blaze-bench/      the measurement rig and the core's first consumer.
│                    See its own CLAUDE.md
├─ blaze-baseline/   the stock arm — same workloads, pristine Burn.
│                    EXCLUDED from the workspace. See its own CLAUDE.md
└─ blaze-gui/        the interactive research platform: an arithmetic simulator that
                     replays the measured rates as a live race. ZERO Burn dependencies,
                     by design. See its own CLAUDE.md
```

## How the five fit together

The arrows are the whole architecture, and every one of them is a decision recorded in the manifest that expresses it.

```
                      ┌──────────────┐
                      │  blaze-core  │   no dependencies at all
                      │  the planner │   Cargo.toml [dependencies] is empty
                      └──────┬───────┘
                    ┌────────┴────────┐
                    │                 │
            ┌───────▼──────┐   ┌──────▼───────┐
            │  blaze-burn  │   │  blaze-bench │
            │ the adapter  │◀──│   the rig    │
            └───────┬──────┘   └──────┬───────┘
                    │                 │
                    └────────┬────────┘
                             ▼
                  vendor/burn-blaze          the PATCHED treatment
                  (burn, burn-wgpu, burn-fusion, burn-std)

            ┌─────────────────┐
            │ blaze-baseline  │──────▶  vendor/burn-stock    the PRISTINE baseline
            │  the stock arm  │
            └─────────────────┘
                    ▲
                    └── networks/ shared BY SOURCE via #[path], never as a crate

            ┌─────────────────┐
            │    blaze-gui    │──────▶  eframe · egui · serde · serde_json ·
            │  the simulator  │         egui_kittest · image     and NOTHING else
            └────────┬────────┘         (the last two are the offscreen screenshot
                     ▼                   instrument's own — no Burn either way)
            assets/measured_rates.json     a COMMITTED FILE, not a crate
            assets/fonts/ (~5.7 MB)        FIVE FACES, also committed files. The
                                           mock's three typefaces are ASSETS rather
                                           than crates, so "nothing else" above is
                                           literally true and the directory is
                                           still the biggest thing in the crate

    The gui has no arrow into Burn, into vendor/, or into any Blaze crate. It
    consumes numbers the other crates measured, but it consumes them from a file
    checked into the repository. That is what lets the app run on a machine with
    no GPU, no Burn checkout, and no build of anything else here.
```

Read left to right, that is one claim per crate:

| Crate | Owns | Deliberately does not know about |
|---|---|---|
| `blaze-core` | the selection logic, as pure code | Burn, GPUs, tensors — anything external sits behind one trait the caller implements |
| `blaze-burn` | translating core's candidates into Burn's fusion controls | how a candidate was chosen |
| `blaze-bench` | workloads, timing protocol, the comparison arms | how a plan is applied |
| `blaze-baseline` | running the same workloads against unpatched Burn | every Blaze crate — that absence is what makes it a baseline |
| `blaze-gui` | replaying measured rates as a live race, and drawing it | Burn, GPUs, and how any number was obtained — it reads a committed file |

Two of those boundaries are load-bearing rather than tidy.

**`blaze-core` depends on nothing** — its `[dependencies]` table is empty, which is stronger than the design's plan of depending on `burn-ir` alone. Why that is worth the constraint is `blaze-core/CLAUDE.md`'s *"It depends on nothing"* section; what matters at this level is only that no crate here may add a dependency to it.

**Burn never depends on Blaze.** The vendored checkout defines a hook and an empty slot; `blaze-burn` fills it at startup. That arrow direction is what keeps the Burn-side patch small enough to survive Burn's refactors and reproducible from `patches/burn.patch` against a fresh clone.

## `blaze-baseline` is a member by directory and excluded from the workspace

The one thing here that will confuse a stranger, so it is the reason this file exists. **Running `cargo build` at the repository root does not build the baseline.**

The root `Cargo.toml` says `members = ["crates/*"]` and then `exclude = ["vendor", "crates/blaze-baseline"]`. The two exclusions are there for different reasons:

```
vendor                    a build input, not a member. Including it pulls
                          Burn's ~30 crates in as first-party code

crates/blaze-baseline     resolves `burn` from vendor/burn-stock, while every
                          other member resolves it from vendor/burn-blaze
```

Cargo cannot write two packages of the same name and version at different paths into one lockfile, and that refusal is correct — their types would not unify anyway. The separation is the measurement, not an obstacle to it: comparing patched Burn against pristine Burn requires two binaries by construction, which is also why this is a separate crate rather than a feature flag on `blaze-bench`.

**`crates/blaze-baseline/CLAUDE.md` owns the consequences** and is the file to open before touching that crate — the second lockfile, the `--manifest-path` build line, the workloads shared by source rather than by crate, and the silent stale-baseline trap that follows from the exclusion. They are recorded once, there, next to the commands that act on them.

## The vendor has two checkouts, and only one of them is the baseline

```
vendor/burn-stock    pinned, pristine, never edited      the CONTROL
vendor/burn-blaze    same pin + patches/burn.patch       the TREATMENT
```

This was corrected in `d606c7d`: the patch had been applied to `burn-stock`, the checkout that exists to stay untouched. Nothing was lost — the working diff and the tracked patch matched at 365 lines — but a modified baseline silently stops being a baseline and the resulting numbers still look fine. `scripts/setup-burn.sh` reconstructs both from the tracked patch and refuses to continue if the baseline has local modifications.

Both directories are gitignored; the patch is the only tracked copy of the Burn-side work.

## What is still ahead

**All five crates are at 1.0.0 as of `6f1cffa`, 2026-08-25** — one batch, both lockfiles regenerated, the owner crossing the 1.0 gate by name at the close of the measurement campaign. Read that commit body rather than a paraphrase for what the version does and does not assert; the short form is that every question the project opened has a measured answer, and that the recorded scope lines (one machine, one framework revision, the selection-time confirm gate still open) are boundaries rather than defects.

`blaze-gui` **now exists**, as of 2026-08-24: the simulator core, the headless pilot, the layout instrument, the app shell, the ignition screen, the landing page and the headline lane. **All six of its pages are now built** — the four styled stubs this file used to record were finished in the 0.3.0 feedback campaign (`5c08dc8`, `2b00794`), and the crate then froze at 1.0.0 as a reference implementation, because the owner's decision of 2026-08-25 is that the public face of this work is the research write-up on the personal website rather than the egui app. Its own `CLAUDE.md` owns the page-by-page state. The root `CLAUDE.md`'s *"the GUI is an interactive research platform, not a dashboard"* entry owns the design, the lightweight constraint, and the agent-pilotable requirement; neither is restated here.

Two things about it belong at this level rather than inside it. **It is the only member with no path into `vendor/`**, which is deliberate and is what the dependency diagram above records. And **the agent-pilotable requirement is met by three flags rather than one**: `--headless` prints the same race the window draws, `--layout-report` draws a page with no window and reports where every string landed, and `--screenshot` (2026-08-24) renders any page to a real PNG through an offscreen `wgpu` device with no window, no surface and no display handle — so the numbers, the layout, and now the actual pixels are all checkable without a screen, which is what let a redesign pass on this crate's own pages run without ever putting a window on the owner's screen.

Nothing else in the folder is pending. The `blaze-core` / `blaze-burn` split that earlier revisions of this file listed as future v2 work has landed: `blaze-core` in `ea0c318`, then `blaze-burn` and `blaze-baseline` together in `9ab838d`, which is also where the adaptive runtime path started running and the patch was first priced against stock Burn. `blaze-bench` became the core's consumer as planned rather than being replaced.

## Conventions

- **File names describe the work inside them**, not the category they belong to: `measure_candidate_plans.rs`, `verify_plan_equivalence.rs`, `enumerate_partition_space.rs` — never `harness.rs` or `utils.rs`. Casing is snake_case rather than the portfolio-standard PascalCase because Rust's `non_snake_case` lint fires on PascalCase module files: the descriptive half of the rule binds, the casing half bends, which is what the rule itself permits. (Verified against every source file in the tree; the only non-descriptive names are `lib.rs`, `main.rs` and `mod.rs`, which are contracts the toolchain looks up by name.)
- **The measurement protocol is a stable interface.** Anything that changes how a sample is taken invalidates comparison with every number already recorded, so it changes with the same care as a public API.
- **Every number carries its provenance** — machine, Burn revision, autotune level, sample count, and the noise band it was measured against. A figure without those is not a measurement. The numbers themselves live in the root `CLAUDE.md`, not here.
- **The dependency arrow never reverses.** Burn takes no path dependency on any Blaze crate, and `blaze-core` takes no dependency on anything. A change that adds either is a change to the architecture, not a convenience.
- **`blaze-gui` stays free of Burn.** `cargo tree -p blaze-gui | grep -i burn` returning nothing is a standing check. The moment it links Burn it stops being runnable by a stranger with no GPU, which is the only reason it exists.

## Place in the whole

This folder is the intellectual core of the 75–85% Blaze / 15–25% Burn split the original design document set (`git show aac9743:README.md`): the planner and its instruments live here, and Burn-side changes stay as small integration hooks. It draws on `vendor/` for the framework under test and on `patches/burn.patch` for the hooks it plugs into; `scripts/` reconstructs both checkouts and drives the comparison runs. The root `CLAUDE.md` is canonical for findings, the decision ledger and every measured result; the `README.md` is canonical for what the project is.
