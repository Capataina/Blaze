# blaze-gui — the interactive research platform

A stranger clones Blaze, runs one command, and watches three training arms race. **Nothing here runs on a GPU.** Every number is arithmetic replayed from rates the project already measured, which is what lets three arms "run" at once, at 25x speed, with a pause button.

```
cargo run -p blaze-gui --release
```

This crate has **zero Burn dependencies** and must keep them. It depends on `eframe`, `egui`, `serde` and `serde_json`, and nothing else. `cargo tree -p blaze-gui | grep -i burn` returning nothing is a standing check.

---

## Current state, 2026-08-24

The foundation. One page is fully built; four are honest stubs that say what will go in them.

```
simulator core        ██████████  done, 30 tests
headless pilot        ██████████  done, JSONL + verdict, exit codes
layout inspector      ██████████  done, every page checked at two sizes
design tokens         ██████████  done, glyphs verified against the font
the flame             ██████████  done, 13 tests, previewable as text
app shell + rail      ██████████  done
ignition              ██████████  done
the headline lane     ██████████  done, the one full page
the research page     ████░░░░░░  thin but real: claim, four results, honest lists
four stub pages       ██░░░░░░░░  styled placeholders naming their planned contents
```

86 tests pass, including three that drive synthetic pointer presses through the real widget tree to prove a rail click changes the page and a transport click reaches the lane. `cargo build` at the workspace root succeeds with this crate in it.

---

## The map

```
blaze-gui/
├─ Cargo.toml
├─ CLAUDE.md                       this file
├─ assets/
│  └─ measured_rates.json          THE ONLY SOURCE OF NUMBERS. Four architectures,
│                                  each with stock rates, the planner's timeline, its
│                                  decision, and a provenance stamp. Embedded with
│                                  include_str!, so the binary is cwd-independent
└─ src/
   ├─ main.rs                      argument parsing and the four entry points:
   │                               window, --headless, --layout-report, --flame-preview
   ├─ load_measured_rates.rs       serde types over the data file, plus lookup
   ├─ simulate_race_from_measured_rates.rs
   │                               THE HEART. Cumulative time, the crossover, the
   │                               planner event stream, the trainer log lines. Pure
   │                               arithmetic; knows nothing about egui
   ├─ run_headless_pilot.rs        the same race printed as JSON Lines
   ├─ inspect_layout_geometry.rs   runs the real interface with no window and reports
   │                               where every string and rectangle landed
   ├─ design_tokens.rs             every colour, type role and glyph. Pages import
   │                               from here and never define a colour of their own
   ├─ place_row_with_left_and_right.rs
   │                               one layout helper: a bounded row with content
   │                               pinned to each edge. Exists because egui's own
   │                               right-alignment did not do what it looks like
   ├─ draw_organic_ascii_flame.rs  the flame field and its painter
   ├─ draw_atmosphere_layers.rs    dot grid, furnace glow, drifting embers
   ├─ show_ignition_overlay.rs     the launch screen
   ├─ run_app_shell.rs             the hover rail, page routing, the frame
   ├─ render_lane_cockpit.rs       the headline lane, the one full page
   ├─ render_research_page.rs      the landing page, thin but real
   ├─ render_stub_page.rs          the four placeholders
   ├─ draw_chart_primitives.rs     axes, ticks, dashed lines, range mapping
   ├─ draw_cumulative_race_chart.rs
   └─ draw_advantage_over_best_stock_chart.rs
```

---

## How to run it

```
cargo run -p blaze-gui --release
    Open the window.

cargo run -p blaze-gui -- --headless --lane headline --steps 2000
    The same race with no window, as JSON Lines, ending in one verdict object.
    --lane headline | guessed-right | guessed-wrong
    --arch attention | mlp1025 | chain | cnn
    Exit 0 on success, 2 on an unknown lane or architecture.

cargo run -p blaze-gui -- --layout-report --page lane
    Draw a page with no window and print where everything landed, then list
    every overlap, overflow and shredded label. Exit 1 if anything is wrong.
    --page research | lane | guessed-right | guessed-wrong | matrix | designer
    --width, --height, --rail-open

cargo run -p blaze-gui -- --flame-preview --seconds 3
    Render the ignition flame as text.

cargo test -p blaze-gui
```

---

## The data contract

`assets/measured_rates.json` is the only place a number enters this crate. Per architecture:

| Field | Meaning |
|---|---|
| `stock_full_ms` | ms per step with the framework fusing everything |
| `stock_none_ms` | ms per step with fusion off |
| `blaze.warm_end_step` | last step of the warm-up; nothing is compared before it |
| `blaze.settle_step` | the step the planner commits on |
| `blaze.sampling_avg_ms` | average step cost while candidates are rotated |
| `blaze.settled_ms` | the committed rate, paid forever after |
| `blaze.decision`, `winning_cut_label`, `winning_cuts` | what it chose, in words and as cut indices |
| `op_count` | how many blocks the plan strip draws |

The adaptive arm's cumulative time is piecewise linear with two knots: it runs at `stock_full_ms` while warming, `sampling_avg_ms` while sampling, `settled_ms` thereafter. **Continuity at both knots is a test, not an assumption.**

**Adding an architecture is a data edit, not a code edit.** Add an object to the array and it is immediately reachable through `--arch`.

---

## Invariants

- **Blaze's settled rate can never be worse than the best stock rate.** The framework's own plan is always one of the candidates it measures. Enforced by a test over the data file.
- **Loss and accuracy are functions of the step alone**, so they are bit-identical across all three arms. That identity is the claim the whole project rests on: fusion changes how long a step takes, never what it computes. The headless verdict re-checks it on every run and reports `loss_identical_across_arms`.
- **Jitter is display only.** Log lines are decorated with a deterministic wobble; clocks, charts, crossovers and verdicts all use the exact model.
- **The run is endless.** No step cap. The model stores no time series, so memory does not grow; the log panes are capped ring buffers.
- **Nothing outside `design_tokens.rs` defines a colour.**

---

## Traps

Each of these produced a plausible-looking result rather than an obvious failure, which is why they are written down.

- **`ui.available_width()` inside a horizontal layout reports the parent's remaining space, which is effectively unbounded.** This is the single most expensive mistake in this crate's history. It stretched the lane's three columns to a combined 4617pt in a 1440pt window and dragged the charts out with them. Derive widths from a number computed while the layout is still top-down, and pass them down explicitly.
- **`ui.scope` inherits the surrounding layout.** A scope inside a horizontal row lays its children out *side by side*, so a column built with `scope` puts its clock beside its title instead of beneath it. Use `allocate_ui_with_layout` with `Layout::top_down`.
- **`Layout::right_to_left` places an item's *left* edge at the rectangle's right edge and grows outward.** Measured directly: a 35pt string in a row ending at x=400 was drawn across 400..435. `place_row_with_left_and_right` right-aligns by choosing the origin instead, which needs the right-hand width to be *measured* rather than guessed.
- **A wrapping label placed beside another widget has no width to wrap inside** and collapses into a vertical column of single words. Put the bullet character inside the string.
- **egui's bundled fonts do not contain `★ ✂ ✓ ✗ ⚙`.** They render as empty boxes. The mockup this app is ported from uses all five. `design_tokens::verified_glyphs` and its tests are the guard; every glyph there was checked against the Hack cmap.
- **`cos(FRAC_PI_2)` is about -4.4e-8 in f32, and a negative base under a fractional exponent is NaN.** NaN fails every comparison, so the flame's inside test was false for every cell in the tip row and the whole row painted solid. The taper is clamped at zero.
- **epaint panics on drop if a font atlas update was never consumed.** The layout inspector has no renderer, so it clears `textures_delta` explicitly each frame.
- **Reduced motion must still the decoration, never the content.** Skipping the repaint request entirely under reduced motion froze the race: clocks stopped, the planner never settled, and the app only advanced when the viewer happened to move the mouse. The lane now ticks at 200ms in that mode.
- **Screenshots are not a layout instrument here.** Capturing the window from a terminal records whatever is actually in front, which is the terminal, and full-screen capture pulls in unrelated private content. `--layout-report` replaced this entirely and is both faster and exact.

---

## Decisions, with what they beat

| Decision | Why | What would reverse it |
|---|---|---|
| Arithmetic simulator, never a runner | Three arms cannot race simultaneously on one GPU, and the app exists to showcase a proven result rather than re-prove it | Nothing. Settled in the root `CLAUDE.md` |
| The app opens on the headline lane, not the landing page | The design record says open on the strongest material, and the lane is the only fully built page | The research page becoming the long animated landing it is meant to be |
| The title, shape and simulation note sit on **two** rows | Measured: they need about 1420pt against 1384pt of usable width, so the right-aligned note drew over the shape text | A shorter note, or a wider minimum window |
| The second chart is `best_stock_time - blaze_time`, one line | It replaces a rejected "gap behind the leader" design that drew all three arms as distance behind whichever was ahead, pinning the leader at zero and making a change of leader look like two lines swapping for no reason | Nothing. The rejected design measured the wrong thing |
| `--always-on-top` was added and removed | Added to make screenshots work; it never produced a usable capture, and the layout report made it pointless | Nothing |
| egui's built-in monospace rather than a bundled JetBrains Mono | The bundled Hack carries every glyph the app draws, checked against its cmap; committing a font binary buys nothing | A glyph the app needs that Hack lacks |
| Crossover returns `Option` | On three of the four architectures the planner picks the same plan a lucky guess would, matches its rate exactly, and never repays the fee. Returning a number there is a division by roughly zero dressed as a forecast | Nothing |

---

## Gaps, and what is deliberately not done

- **The research page is thin.** It carries the claim, the four measured results and the honest win/lose lists. The long, skimmable, animation-first landing described in the root `CLAUDE.md` is a later pass.
- **Four pages are stubs**: you guessed right, you guessed wrong, the evidence matrix, design your own. Each names its planned contents on screen.
- **The fusion concept animation from the mockup is not ported** (the three looping op-block panels on the landing page). The lane's plan strip does the same job in the one place it currently matters.
- **Visual quality is unverified.** Layout *correctness* is checked exhaustively by `--layout-report`; whether the result is beautiful is a human judgement nobody has made yet. Say so rather than implying a design review happened.
- **The lane is fixed to attention.** The other three architectures are reachable headless through `--arch` but have no page.
- **The candidate strip and the log narration rotate on different schedules.** The plan strip cycles its candidate cut sets every 40 steps (`render_lane_cockpit`), while the log's "trying [2 5]" lines land at evenly spaced points between the pilot's end and the settle step (`simulate_race_from_measured_rates`). Both are honest, neither is wrong, and they do not agree with each other: the strip can be showing one cut set while the log has just announced another. A polish pass should drive the strip from the same event timeline the log uses, so the two always say the same thing.
- **Reduced motion is honoured but only lightly tested.** The flame holds still, ignition is skipped, the atmosphere stops, and the lane keeps advancing on a 200ms tick, which is asserted. Whether the result feels right to someone who needs that setting is unjudged.

## Place in the whole

A leaf. Nothing in the workspace depends on this crate, and it depends on nothing in the workspace. It reads numbers that `blaze-bench` and `blaze-core` produced, but it reads them from a committed JSON file rather than from those crates, which is what keeps the Burn dependency at zero and lets the app run on a machine with no GPU and no Burn checkout.

The root `CLAUDE.md` owns every measured result and the design record that produced this crate; `crates/CLAUDE.md` owns the boundary between the workspace members.
