# blaze-gui — the interactive research platform

A stranger clones Blaze, runs one command, and watches three training arms race. **Nothing here runs on a GPU.** Every number is arithmetic replayed from rates the project already measured, which is what lets three arms "run" at once, at 25x speed, with a pause button.

```
cargo run -p blaze-gui --release
```

This crate has **zero Burn dependencies** and must keep them. It depends on `eframe`, `egui`, `serde`, `serde_json`, `egui_kittest` and `image`, and nothing else. `cargo tree -p blaze-gui | grep -i burn` returning nothing is a standing check. The last two are the offscreen screenshot instrument's own: `egui_kittest`'s `wgpu` feature builds a `wgpu::Device` with no display handle and no surface (reusing the `wgpu` that `eframe`'s own `wgpu` feature already pulls in), and `image` is what turns its readback into a PNG on disk. Neither adds Burn to the tree, and both are already in the workspace lock via other members, so this cost no new dependency tree.

---

## Current state, 2026-08-24

Two pages are fully built; four are honest stubs that say what will go in them.

```
simulator core        ██████████  done, 30 tests
headless pilot        ██████████  done, JSONL + verdict, exit codes
layout inspector      ██████████  every page at two window sizes, both rail states,
                                  scrolling pages again at full content height, PLUS
                                  edge-inset and card-gutter laws (2026-08-24) that
                                  catch a card with no breathing room, which overlap
                                  and overflow checks structurally cannot see
design tokens         ██████████  done, glyphs verified against the font
screenshot instrument ██████████  done: offscreen wgpu, every page, no window ever
                                  opens — the redesign fleet's whole feedback loop
the flame             ██████████  the v11 corpus engine, 30 tests, equal
                                  to its spec cell for cell
app shell + rail      ██████████  done
ignition              ██████████  done
the headline lane     ██████████  done: three arm columns and three charts
the research page     ██████████  done: ported to the approved mockup
step-time noise       ██████████  done, every line wobbles inside its measured band
four stub pages       ██░░░░░░░░  styled placeholders naming their planned contents
```

164 tests pass as of the edge-inset and card-gutter checks (2026-08-24), including six that drive synthetic pointer presses through the real widget tree to prove a rail click changes the page and a transport click reaches the lane, and a PNG-capture path (`capture_page_as_png`, landed concurrently with the geometry work below) with its own tests. `cargo build` at the workspace root succeeds with this crate in it. **This count is a snapshot rather than an invariant** — it has moved twice in one day already and will keep moving; a stale figure here should be re-measured with `cargo test -p blaze-gui` rather than trusted.

---

## The map

```
blaze-gui/
├─ Cargo.toml
├─ CLAUDE.md                       this file
├─ assets/
│  ├─ measured_rates.json          THE ONLY SOURCE OF NUMBERS. Four architectures,
│  │                               each with stock rates, the planner's timeline, its
│  │                               decision, and a provenance stamp. Embedded with
│  │                               include_str!, so the binary is cwd-independent
│  ├─ flame_corpus.txt             The flame's shape source: 149 frames of ASCII level
│  │                               grids from four reference animations, generated from
│  │                               design/flame/flame-data.js by the command in its own
│  │                               header. SOURCE ORDER IS LOAD-BEARING
│  └─ flame_lab_reference_frames.txt
│                                  Four frames rendered by design/flame/flame-lab.html
│                                  itself in node. The flame's port test asserts equality
│                                  against them, cell for cell
└─ src/
   ├─ main.rs                      argument parsing and the five entry points:
   │                               window, --headless, --layout-report, --screenshot,
   │                               --flame-preview
   ├─ capture_page_as_png.rs       the offscreen screenshot instrument: renders any page
   │                               to a real PNG with no window, no surface, no display
   │                               handle. `egui_kittest::wgpu::WgpuTestRenderer`, driven
   │                               by hand rather than through its own `Harness`, so
   │                               `RawInput::time`/`predicted_dt` stay under this
   │                               module's own control for deterministic `--frame N`
   ├─ load_measured_rates.rs       serde types over the data file, plus lookup
   ├─ simulate_race_from_measured_rates.rs
   │                               THE HEART. Cumulative time, the crossover, the
   │                               planner event stream, the trainer log lines. Pure
   │                               arithmetic; knows nothing about egui
   ├─ run_headless_pilot.rs        the same race printed as JSON Lines
   ├─ inspect_layout_geometry.rs   runs the real interface with no window and reports
   │                               where every string and rectangle landed. PLUS, since
   │                               2026-08-24: edge-inset and card-gutter laws that
   │                               catch a card with no breathing room against the
   │                               window edge, the rail, or a sibling card — the class
   │                               of defect overlap/overflow checks cannot see, since
   │                               "flush against the edge" collides with nothing
   ├─ design_tokens.rs             every colour, type role and glyph. Pages import
   │                               from here and never define a colour of their own
   ├─ place_row_with_left_and_right.rs
   │                               one layout helper: a bounded row with content
   │                               pinned to each edge. Exists because egui's own
   │                               right-alignment did not do what it looks like
   ├─ sample_step_time_noise.rs    the wobble every jagged line is drawn from: deterministic
   │                               value noise keyed on (arm, step), scaled to each arm's
   │                               MEASURED band. Borrows the flame's value_noise rather than
   │                               growing a second hash. Owns the envelope cap that stops a
   │                               long run manufacturing a win the arithmetic denies
   ├─ sample_flame_noise.rs        the hash and value noise the flame is built on,
   │                               transcribed from the lab page rather than
   │                               reimplemented. See its own module note on why the
   │                               multiply happens in f64
   ├─ load_flame_corpus.rs         parses assets/flame_corpus.txt into the engine's
   │                               38 by 56 grid, and builds the natural-successor chain
   ├─ build_flame_eigenbasis.rs    what the flame learns from the corpus before drawing:
   │                               the similarity-thresholded jump graph and the six
   │                               eigenflames. Built once per process behind a OnceLock
   ├─ draw_organic_ascii_flame.rs  the flame engine and its painter: the video-texture
   │                               walk, the two timescales, the distance transform, the
   │                               glyph and colour mapping
   ├─ draw_atmosphere_layers.rs    dot grid, furnace glow, drifting embers
   ├─ show_ignition_overlay.rs     the launch screen
   ├─ run_app_shell.rs             the hover rail, page routing, the frame
   ├─ render_lane_cockpit.rs       the headline lane, the one full page
   ├─ render_research_page.rs      the landing page. Returns the page a call to action
   │                               asked for; the shell owns routing. Two-column blocks
   │                               stack below 980pt of content width
   ├─ render_stub_page.rs          the four placeholders
   ├─ draw_diverging_bars.rs       bars anchored at zero: right for a gain, left for a
   │                               loss, at equal weight. Linear or signed-logarithmic,
   │                               because +1411% and -4.2% cannot share a linear axis
   ├─ draw_fusion_concept_panels.rs
   │                               the three looping op-block diagrams that say what
   │                               fusion IS. The intermediate panel reshuffles to a
   │                               different legal partition on each loop, because the
   │                               point is that it is a space rather than a third setting
   ├─ draw_chart_primitives.rs     axes, ticks, dashed lines, range mapping
   ├─ draw_cumulative_race_chart.rs
   │                               solid lines are the run as drawn, dashed are the exact model
   ├─ draw_step_latency_chart.rs   milliseconds per step, per arm. The only view where the
   │                               wobble is both true AND visible, and the only one where the
   │                               planner's commit reads as a step rather than a slope change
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

cargo run -p blaze-gui -- --screenshot lane --out /path/to/lane.png --size 1440x920 --frame 30 --rail-open
    Render one page offscreen to a real PNG. No window, no surface, no display
    handle anywhere in the call path — see the no-window contract below.
    Pages: research | lane | guessed-right | guessed-wrong | matrix |
    designer | ignition (the launch overlay itself, mid-fade).
    --size defaults to 1440x920. --frame defaults to 30 (half a second of
    simulated time) and must stay there or higher for a page carrying an
    `egui::Area` — see capture_page_as_png's own module doc and the trap
    below for why. Exit 2 on an unknown page or a write failure.

cargo run -p blaze-gui -- --flame-preview --seconds 3
    Render the ignition flame as text.

cargo test -p blaze-gui
```

### The no-window contract

Permanent for the whole redesign fleet, per the owner's standing instruction: nothing in this crate may open a visible window, steal focus, or appear in the dock, on a machine in active personal use. `--screenshot` is built to that contract rather than around it. `egui_kittest::wgpu::WgpuTestRenderer` builds its `wgpu::Device` through `WgpuSetupCreateNew::without_display_handle()` — no surface is ever requested, and adapter selection is sorted to prefer a software rasteriser over any GPU (read directly from `egui_kittest-0.36.1/src/wgpu.rs` at the pinned version, not assumed from its name). Nothing in `capture_page_as_png.rs`, or in anything it calls, constructs a winit event loop or invokes `eframe::run_native` — the only place in this crate that does either is `main.rs`'s window entry point, which `--screenshot` never reaches. `capture_page_as_png::tests::capturing_a_page_opens_no_window` is the acceptance test.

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
| `noise_band_pct` | half the p5-p95 spread of the bench's samples, per arm. Every jagged line is scaled to this |
| `fusion_worth_pct` | what the framework's fuse-everything rule is worth here, from the root record's result matrix |
| `headline_pct`, `headline_verdict`, `headline_tone` | the figure and words the landing page's card leads with |

**`headline_pct` is not always `fusion_worth_pct`, and that is deliberate.** On attention the rule itself is worth about +4%, while the intermediate plan the rule cannot express sits 4.2% below the framework's pick. The card leads with the second because it is the one that makes the point; the magnitude bars use the first because their caption claims to be about the rule. `provenance.fusion_worth_note` carries the same sentence in the data file.

**Only attention's bands were measured per arm.** The gate table records one band per plan there (0.56 / 0.37 / 0.46). The residual MLP carries the single band its sweep recorded, 1.64, on all three arms. The chain and the CNN have no recorded band at all and carry 0.7, the bench's cross-round figure for a different workload. That substitution is named in `provenance.noise_note` and is the first thing to correct if those two are ever re-measured.

The adaptive arm's cumulative time is piecewise linear with two knots: it runs at `stock_full_ms` while warming, `sampling_avg_ms` while sampling, `settled_ms` thereafter. **Continuity at both knots is a test, not an assumption.**

**Adding an architecture is a data edit, not a code edit.** Add an object to the array and it is immediately reachable through `--arch`.

---

## Invariants

- **Blaze's settled rate can never be worse than the best stock rate.** The framework's own plan is always one of the candidates it measures. Enforced by a test over the data file.
- **Loss and accuracy are functions of the step alone**, so they are bit-identical across all three arms. That identity is the claim the whole project rests on: fusion changes how long a step takes, never what it computes. The headless verdict re-checks it on every run and reports `loss_identical_across_arms`.
- **The wobble is display only, and the split now runs through the charts rather than around them.** This invariant used to read "clocks, charts, crossovers and verdicts all use the exact model", and half of it stopped being true when the lines became walks. What holds now: clocks, crossovers, selection fees, the forecast half of every line and every headless verdict field use the exact model, and the drawn portion of a line uses the exact model plus a bounded wobble. Anything a viewer could read as a number is exact; only the shape of a line is decorated.
- **The wobble can never manufacture a win the arithmetic denies.** Three of the four architectures have no crossover: Blaze matches the best stock rate and stays behind by the fee forever. A cumulative wobble whose envelope kept growing would eventually cross that line and the picture would claim something the record explicitly disavows, so the envelope is capped at 50,000 steps. Enforced by a test that sweeps to ten million steps and re-derives the bound from the data file.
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
- **A port of a numeric program is a port of its rounding, not only its formulas.** The flame engine matched its reference exactly at frame 30 and differed in 455 of 2128 cells by frame 120, because the crossfade counter was an `f32` accumulating a sixth per update while the reference accumulates in `f64`. The drift moved a transition boundary by a whole frame, and from there the walk was on a different path for good. A second instance of the same class: the frame distance that ranks jump candidates subtracted in `f32` and widened afterwards, which moved the result by one part in ten million and swapped two equally distant candidates. Neither looked wrong on screen. Both were caught only by asserting equality against reference frames, which is why that fixture exists.
- **epaint panics on drop if a font atlas update was never consumed.** The layout inspector has no renderer, so it clears `textures_delta` explicitly each frame.
- **Reduced motion must still the decoration, never the content.** Skipping the repaint request entirely under reduced motion froze the race: clocks stopped, the planner never settled, and the app only advanced when the viewer happened to move the mouse. The lane now ticks at 200ms in that mode.
- **The flame's walk never leaves the torch, and that is the approved behaviour.** `design/flame/CLAUDE.md` describes it as torch-weighted about 3:1 with anime admitted at 0.33, which reads as a mix of the four reference animations. It is not one: jump candidates are the frames most similar to the natural successor, similar frames come from the same animation, and the similarity threshold is tight enough that no torch frame has a non-torch candidate. Confirmed by driving the lab page itself in node over 6000 frames on four seeds: source hits are `[6000, 0, 0, 0]` every time, with about 315 jumps genuinely taken inside the torch. The other three animations still shape every frame through the eigenflame basis, which is built over all 149. There is a test pinning this so nobody "fixes" it into a mix.
- **A scrolling page checked at window height is mostly unchecked, and nothing says so.** egui culls a widget whose rectangle falls outside the clip rectangle, so a `Label` below the fold is laid out and never painted, and an instrument that collects painted shapes cannot see it. Measured on the landing page: 54 strings at a 920pt frame against 65 at 1800pt, the missing eleven being a whole section heading, its lede, its caption and both honest cards. What made it easy to miss is that `allocate_painter` bypasses the visibility check, so the *bar charts* inside that section were present and only the prose around them was absent - the report looked plausible. Scrolling pages are now checked at 1800pt as well, and a test asserts that an even taller frame finds nothing more.
- **A row that reserves its own width by formula under-reserves it, and the overflow expands the card instead of clipping.** The chart card's legend reserved `13 + 10 + 8` per entry and needed `13 + spacing + label + spacing`, because egui inserts `item_spacing.x` between *every* pair of widgets and each entry is two of them. It was 22pt short and had been for as long as the legend existed; it fitted only because the heading beside it had slack. Renaming one entry from "forecast" to "exact model" spent the last of that slack, and the result was not a clipped legend: the overflow widened the card to 1363pt inside a 1326pt column and put its right border 7pt outside a 1440pt window, so the border simply was not drawn. Reserve by summing what each widget actually consumes, spacing included, and read `spacing` from the `Ui` rather than hard-coding the token's value.
- **The lane has no spare row, and the thing that proves it is the 1080x720 rail-open case.** Adding a single 12pt line of provenance text fitted at 1440x920 and pushed the transport controls off the bottom at the enforced minimum size with the rail expanded. A claim that belongs to a chart gets *painted* on the chart, where it costs no layout; a third chart goes inside the card the other two already share, by re-apportioning a height that exists. Check every size and both rail states, not the default one.
- **A desktop screenshot was never a layout instrument here, and still is not — but an offscreen render now is.** This trap used to end the sentence at "`--layout-report` replaced this entirely and is both faster and exact," which was true and is now also incomplete: it described *desktop capture* (a terminal command grabbing whatever is actually on screen, or a full-screen capture pulling in unrelated private content), and `--layout-report` is still the right tool for *geometry* — overlap, overflow, wrapping. What changed on 2026-08-24 is that a second, different need appeared: the redesign fleet needs to *look at* a page, not just verify its rectangles, and geometry correctness says nothing about whether a page is beautiful. `--screenshot` answers that need without touching a desktop screenshot at all: `capture_page_as_png.rs` renders offscreen through `egui_kittest::wgpu::WgpuTestRenderer` — no window, no surface, no display handle, so none of the original trap's problems (the terminal in the frame, private content in a full-screen grab) can occur, because there is no screen being captured in the first place. The two tools stay complementary rather than either replacing the other: `--layout-report` for provable geometry, `--screenshot` for a real image to compare against `design/gui-mock/blaze-gui-mockup.html`.
- **Frame 0 of a freshly shown `egui::Area` is invisible, and frame 3 is still translucent — both look like plausible captures.** Found while building `--screenshot ignition`, which draws the launch overlay inside an `Area`. At `--frame 0` egui runs the area's first-ever appearance as an invisible **sizing pass** (`Prepared::content_ui` sets `.sizing_pass().invisible()` because the content's size isn't known yet, and `Painter::add` turns every shape the pass emits into `Shape::Noop` — `egui-0.36.1/src/containers/area.rs` and `src/painter.rs`), so the capture was byte-identical to the page underneath with no overlay at all: no panic, no blank file, a completely plausible-looking wrong image. Resolving the sizing pass is not the same as being opaque, either: `Area` defaults to `fade_in(true)`, ramping its own opacity in over `ctx.global_style().animation_time` (0.2s by default) through `Ui::multiply_opacity`, independently of any fade the app itself manages — at `--frame 3` (0.05s) a card the overlay should fully hide still read through at roughly half strength. `DEFAULT_FRAME` (30, half a second) is comfortably past both, which is why every capture in this crate that wants a *settled* frame uses it rather than an early one, and why the default is 30 rather than something smaller that would have looked fine on every page except the one that carries an `Area`. Pinned by `capture_page_as_png::tests::the_ignition_overlay_is_invisible_on_its_own_first_frame_and_visible_by_the_next` and `...the_areas_own_fade_in_needs_the_animation_time_to_fully_elapse_not_just_one_frame`.
- **A defect can be inside the window, collide with nothing, and still be wrong — the instrument reported 24/24 clean on a page the owner could see was broken.** "Blaze adaptive touching the right side border" on the lane was invisible to overlap, overflow and shredded-label checks because a card flush against the window edge is none of those; it is inside the viewport and touches no other shape. The fix (2026-08-24) is two more laws on `LayoutSnapshot`, `edge_inset_violations()` and `card_gutter_violations()`, both gated on a new **card-class** classification rather than on raw geometry, because a naive "nothing within 20pt of the edge" rule fires constantly on things that are correct by design:
  - **Card-class** means filled with `design_tokens::PANEL` or `PANEL2` (the only fills `card()`, `card_warm()` and the lane's arm-column frame use) **and** at least 40pt tall and 60pt wide. The size floor is deliberately generous on both sides: the plan-strip and fusion-diagram operation blocks are drawn with the same `PANEL2` fill, at 15-18pt tall, specifically so a viewer reads them as part of the surrounding card rather than as chips — without the size floor, every one of those blocks would be graded as an independent card and the gutter law would fire on their 1-3pt internal spacing, exactly the false positive the brief for this change called out by name.
  - **Exempt: the full-viewport atmosphere paint.** A rect the size of the whole window is the dot grid / furnace glow background, edge-flush on all four sides by design; `is_full_viewport()` excludes anything within 2pt of the viewport's own width and height before it ever reaches the card-class test.
  - **Exempt: the nav rail itself**, and — this is the one that matters — **the left-inset law measures against the rail's own right edge, not against window x=0.** `rail_right_edge()` finds it geometrically (a rect flush at x=0, spanning the full viewport height, under half the window's width) rather than importing `run_app_shell`'s private `RAIL_COLLAPSED`/`RAIL_EXPANDED` constants. Measuring against x=0 instead would pass a page whose content is crushed against the rail at every window size, because the rail itself is always closer to x=0 than 20pt.
  - **Exempt: a card-class rect nested inside a larger card-class rect** (`card_class_rects()` drops any candidate fully contained by a bigger one) — a log pane or chip legitimately touches its parent's own inner padding, and a contained rect can never be closer to the window edge than its container, so checking it separately would only ever double-count the same finding, never catch a new one. Nothing in the app nests one card-class fill inside another today; this exists so the next page redesign that does add one does not need a second pass on the instrument.
  - **The bottom edge is only checked on a non-scrolling page** (`LayoutSnapshot.scrolls`, which already existed for the off-screen check) — content ending above the fold on a scrolling page is the page working, not a starved card.
  - **The gutter law needs "same row" or "same column", not just proximity**, or two cards in different sections of a scrolling page that happen to share an x-range would read as a crushed column. `overlap_fraction()` requires the shorter card's own extent to overlap the other's by more than half before a gap between them counts as a gutter at all.

  **What this proved, the moment it ran on the real app rather than on synthetic tests:** the lane's third arm column sits at 0pt from the right window edge at every one of the four size/rail combinations this crate supports — the exact defect reported, reproduced and pinned as a regression test (`the_lane_reports_exactly_the_known_right_edge_defect_and_nothing_else_new`). It also found a second, independent instance of the same class on the research page's "no single rule survives all four" bar-magnitude grid: the rightmost (CNN) card sits 8pt from the right edge at 1440x920 with the rail expanded, and 2pt from the right edge at 1080 width regardless of rail state. Both are recorded in Gaps below, unfixed — fixing either would have destroyed the evidence that the law works, and page fixes are out of this change's scope.

---

## Findings

- **A physically honest cumulative wobble is invisible, and that is not a bug to fix by exaggerating it.** Cumulative time is a running total, so a walk of 400 steps each varying by attention's measured 0.46% deviates from its own straight line by about 1.6 ms. Measured headless: max drawn-versus-exact deviation 0.0016 s over 400 steps. On a 17-second axis in a 379pt chart that is 0.036pt, which is a thirtieth of a pixel. The cumulative lines therefore *are* walks and still read as straight, correctly. Per-step latency is where the same variation appears at full amplitude, which is why `draw_step_latency_chart` exists rather than the wobble being scaled up until it showed. Scaling it up would have meant drawing variability the machine never had, on the one project whose whole argument is that you measure instead of guessing.

## Decisions, with what they beat

| Decision | Why | What would reverse it |
|---|---|---|
| Arithmetic simulator, never a runner | Three arms cannot race simultaneously on one GPU, and the app exists to showcase a proven result rather than re-prove it | Nothing. Settled in the root `CLAUDE.md` |
| The app opens on the headline lane, not the landing page | The root `CLAUDE.md`'s design record pins this: an app opens on its strongest material, and the lane is the demonstration everything else exists to set up. **The reason used to be "the lane is the only fully built page", and that reason expired** when the landing page was ported to its mockup; the decision did not expire with it, because it never rested on which pages happened to be finished | The owner deciding the landing page is now the stronger opening. That is a judgement about the material, not a consequence of any page being built |
| The title, shape and simulation note sit on **two** rows | Measured: they need about 1420pt against 1384pt of usable width, so the right-aligned note drew over the shape text | A shorter note, or a wider minimum window |
| The second chart is `best_stock_time - blaze_time`, one line | It replaces a rejected "gap behind the leader" design that drew all three arms as distance behind whichever was ahead, pinning the leader at zero and making a change of leader look like two lines swapping for no reason | Nothing. The rejected design measured the wrong thing |
| `--always-on-top` was added and removed | Added to make screenshots work; it never produced a usable capture, and the layout report made it pointless | Nothing |
| `design/flame/` is the flame's canonical spec, and iteration happens in the lab before the port | The spec is a working program, not a description: `flame-lab.html` runs the approved engine in a browser in seconds, where the Rust port needs a build and a window. Eleven versions were needed to find this flame and most were rejected on sight | Nothing. Changing the flame means changing the lab first, checking it in a browser, then regenerating `assets/flame_lab_reference_frames.txt` and re-porting |
| The corpus ships as plain text rather than as a binary blob or generated Rust | 347 KB either way once it is in the binary, and text diffs sanely, can be eyeballed, and carries its own regeneration command in its header. A binary blob buys about 170 KB and costs the ability to read it | The corpus growing by an order of magnitude, or the parse showing up in a startup profile. It currently does not: the whole model build is 20ms in release |
| The eigen decomposition is computed at startup rather than committed | It is 20ms once per process, shared by both flames through a `OnceLock`. Committing derived eigenvectors would add a second artefact that can silently disagree with the corpus it came from | The build cost reaching a point where it is visible on the ignition screen |
| The flame keeps the caller's grid, so the ignition body is about 9% wider than the lab's | The corpus is portrait at 38:56 and the ignition grid is square. Correcting it means changing the caller's grid, which moves the wordmark and everything under it, and the brief for this change was the flame alone | Someone deciding the ignition screen's proportions are worth re-laying out |
| egui's built-in monospace rather than a bundled JetBrains Mono | The bundled Hack carries every glyph the app draws, checked against its cmap; committing a font binary buys nothing | A glyph the app needs that Hack lacks |
| Jagged solid lines, smooth dashed ones | A straight line claims an identical slope at every point, which is what reads as fake, and real step times vary. Drawing the forecast smooth and the past jagged also renders the project's own method: derive it, then watch reality arrive at it | Nothing. The split is the honesty contract |
| The wobble is deterministic value noise keyed on `(arm, step)`, not a generator | A chart samples at whatever resolution the window happens to be, in whatever order, so a stateful generator would give a different answer each time it was asked and `--headless` would stop being reproducible. Verified: two headless runs of 400 steps are byte-identical | Nothing |
| The wobble reuses the flame's `value_noise` | It is already here, already deterministic, already tested against reference values, and the flame is frozen. Writing a second hash beside it would be a reimplementation with no offsetting benefit | The flame modules ceasing to be frozen |
| A third chart inside the existing card, not a new row | The lane is a fixed single screen; a new row was measured pushing the controls off the bottom at 1080x720. Re-apportioning the card's own height costs nothing and keeps all three charts on one x-domain, so a vertical line through the settle step reads in all three at once | The lane gaining a scroll, which would change what the layout report counts as a defect |
| `headline_pct` is a separate field from `fusion_worth_pct` | They are different measurements and disagree on attention. Deriving either from the bundled rates gives neither: the rates are branch-2 runtime figures and the matrix is bench, so a derivation would quietly print +1336% where the record says +1411% | A single bench-derived rate set replacing both |
| The landing page's headline chart diverges from zero, where the mockup's bars were one-sided | A one-sided bar can only draw a magnitude, and Blaze *loses* on three of four architectures against a user who already knew the right setting. A chart unable to draw a loss would have made the honesty a caption instead of a shape. Named as a deviation from the approved mockup rather than made silently | The comparison ceasing to have two directions in it |
| The four cards lead with `headline_pct`, the magnitude bars with `fusion_worth_pct` | They disagree on attention, and both are measured: the rule is worth about +4% there, while the intermediate plan the rule cannot express sits 4.2% below the framework's pick. The cards want the second, the bars' caption claims the first | A single figure that answers both questions |
| Two-column blocks stack below 980pt of content width | The mockup's own breakpoint, and it is load-bearing rather than cosmetic: at 1080pt with the rail open the hero's right column is 318pt and a fusion panel's title and tag need 347pt between them, measured drawn on top of each other | Panels whose copy fits in a third of a narrow window |
| The landing page reports a navigation target instead of setting the page | It is drawn from inside a `match` on the field it would have to change. Returning a destination keeps routing in the shell, where it already lives | Page state moving out of the shell |
| Crossover returns `Option` | On three of the four architectures the planner picks the same plan a lucky guess would, matches its rate exactly, and never repays the fee. Returning a number there is a division by roughly zero dressed as a forecast | Nothing |

---

## Gaps, and what is deliberately not done

- **The lane's third arm column is flush against the right window edge, at every supported size and rail state.** Caught by the edge-inset law landed 2026-08-24 (see Traps), reproduced as `inspect_layout_geometry::tests::the_lane_reports_exactly_the_known_right_edge_defect_and_nothing_else_new`. `--layout-report --page lane` now exits 1 on this alone. This is the owner's own reported defect ("Blaze adaptive touching the right side border") and is left unfixed on purpose: the fix belongs to the lane's page-redesign pass, not to the instrument that found it, and fixing it here would have removed the evidence that the new law actually catches something.
- **The research page's four-way magnitude-bar grid ("no single rule survives all four") has the same class of defect on its rightmost card.** 8pt from the right edge at 1440x920 with the rail expanded; 2pt from the right edge at 1080 width regardless of rail state. Both are the same mechanism: the grid divides available width evenly across four columns with a fixed inter-card gap and reserves no trailing margin, so the rightmost column's right edge tracks the content area's right edge exactly, and whatever slack existed evaporates the moment the content area narrows (rail expanding, or a narrower window). Not part of the lane's redesign scope; whoever next touches this section of the research page owns it.
- **The landing page's appearance is unjudged.** Its geometry is checked exhaustively at four sizes plus a tall frame, its spacing rhythm was matched to the mockup's own margins, and every block it should carry is asserted present. Whether it *looks* like the approved mockup is a human judgement nobody has made, and the layout report cannot make it.
- **The landing page's win/loss tripwire will fire on the next architecture, by design.** `the_page_shows_three_losses_and_one_win` asserts exactly that ratio, and the 4/4/4 sweep is the next thing in the project's queue, so the first architecture added will break it. That sits against this file's own claim that adding an architecture is a data edit rather than a code edit, and the tension is deliberate: the assertion exists so that a data edit which quietly turns every bar warm gets a human's attention. Update the expected counts in the same change that adds the architecture, and treat a failure as a prompt rather than a defect.
- **The advantage chart's y-domain samples the noisy curve at 49 points.** At a very long horizon on an architecture with no crossover the per-pixel line can exceed that domain by up to the two arms' combined wobble, which on the residual MLP is about 0.7 s against a domain of 1.2 times a 1.5 s fee. Unreachable today, because the lane is fixed to attention, and it becomes reachable the moment another architecture gets a page.
- **Four pages are stubs**: you guessed right, you guessed wrong, the evidence matrix, design your own. Each names its planned contents on screen.
- **The chain's and the CNN's noise bands were never measured.** They carry 0.7%, borrowed from the residual MLP's cross-round figure, and are labelled as a substitution in the data file's `noise_note`. Everything drawn from them is the right shape and the wrong amplitude.
- **Visual quality is unverified.** Layout *correctness* is checked exhaustively by `--layout-report`; whether the result is beautiful is a human judgement nobody has made yet. Say so rather than implying a design review happened.
- **The flame's fidelity is proven, its appearance is not.** The engine reproduces `design/flame/flame-lab.html` at every one of 2128 cells on four reference frames, twenty seconds apart and on two seeds, so the port is right. What nobody has judged is the *painting*: the lab draws square cells with a 1.35x font, and this app draws 0.62-aspect character cells with a 1.4x font, so glyph density and overlap differ from the lab whatever the engine does. If the flame ever looks wrong beside the lab, that geometry is the first thing to look at and the engine is the last.
- **The flame was accepted as stop-gap quality.** `design/flame/CLAUDE.md` records the owner's words: a dedicated session to perfect it is planned. This port is faithful to what was accepted, not to what it will become.
- **The lane is fixed to attention.** The other three architectures are reachable headless through `--arch` but have no page.
- **The candidate strip and the log narration rotate on different schedules.** The plan strip cycles its candidate cut sets every 40 steps (`render_lane_cockpit`), while the log's "trying [2 5]" lines land at evenly spaced points between the pilot's end and the settle step (`simulate_race_from_measured_rates`). Both are honest, neither is wrong, and they do not agree with each other: the strip can be showing one cut set while the log has just announced another. A polish pass should drive the strip from the same event timeline the log uses, so the two always say the same thing.
- **Reduced motion is honoured but only lightly tested.** The flame holds still, ignition is skipped, the atmosphere stops, and the lane keeps advancing on a 200ms tick, which is asserted. Whether the result feels right to someone who needs that setting is unjudged.

## Place in the whole

A leaf. Nothing in the workspace depends on this crate, and it depends on nothing in the workspace. It reads numbers that `blaze-bench` and `blaze-core` produced, but it reads them from a committed JSON file rather than from those crates, which is what keeps the Burn dependency at zero and lets the app run on a machine with no GPU and no Burn checkout.

The root `CLAUDE.md` owns every measured result and the design record that produced this crate; `crates/CLAUDE.md` owns the boundary between the workspace members.
