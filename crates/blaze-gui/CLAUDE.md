# blaze-gui — the interactive research platform

A stranger clones Blaze, runs one command, and watches three training arms race. **Nothing here runs on a GPU.** Every number is arithmetic replayed from rates the project already measured, which is what lets three arms "run" at once, at 25x speed, with a pause button.

```
cargo run -p blaze-gui --release
```

This crate has **zero Burn dependencies** and must keep them. It depends on `eframe`, `egui`, `serde`, `serde_json`, `egui_kittest` and `image`, and nothing else. The three bundled typefaces are **assets, not dependencies** — `assets/fonts/`, embedded with `include_bytes!`, all SIL Open Font License 1.1 (Space Grotesk v2.0.0, Inter v4.1, JetBrains Mono NL). `cargo tree -p blaze-gui | grep -i burn` returning nothing is a standing check. The last two *dependencies* — `egui_kittest` and `image` — are the offscreen screenshot instrument's own: `egui_kittest`'s `wgpu` feature builds a `wgpu::Device` with no display handle and no surface (reusing the `wgpu` that `eframe`'s own `wgpu` feature already pulls in), and `image` is what turns its readback into a PNG on disk. Neither adds Burn to the tree, and both are already in the workspace lock via other members, so this cost no new dependency tree.

**`design/gui-mock/blaze-gui-mockup.html` is the design authority.** When this crate's rendered output and the mock disagree, the mock wins — every colour, radius, spacing value and CSS class this crate's `design_tokens.rs` and component layer carry was read directly out of that file's stylesheet, cited by its own CSS rule where it matters. `--screenshot` (below) is how a page redesign checks the two against each other without ever putting a window on screen.

---

## Current state, 2026-08-24

Two pages are fully built; four are honest stubs that say what will go in them. The shared component layer (its own section below) landed the same day, after the pages themselves, and every existing bare `ui.button`/`ui.label` call site the mock specifies a real component for has been migrated onto it.

**The mock's own three typefaces landed last, in `d3b9eec`**, closing what this file had recorded as the crate's largest remaining fidelity gap: headings the mock sets in Space Grotesk 700 had been rendering in egui's Ubuntu-**Light**, because egui cannot synthesise a weight it has no face for. That swap moved every text metric in the app at once and called in four hardcoded height reserves that had silently encoded the old font's metrics — see the Traps entry that owns them.

```
simulator core        ██████████  done, 30 tests
headless pilot        ██████████  done, JSONL + verdict, exit codes
layout inspector      ██████████  every page at two window sizes, both rail states,
                                  scrolling pages again at full content height, PLUS
                                  edge-inset and card-gutter laws (2026-08-24) that
                                  catch a card with no breathing room, which overlap
                                  and overflow checks structurally cannot see, PLUS a
                                  clip-rect-aware collector and a letter-spaced-run
                                  reconstruction pass (2026-08-24, component layer)
design tokens         ██████████  done: the mock's three families bundled and loaded
                                  here, glyphs verified against the fallback's cmap
screenshot instrument ██████████  done: offscreen wgpu, every page, no window ever
                                  opens — the redesign fleet's whole feedback loop
the flame             ██████████  the v11 corpus engine, 30 tests, equal
                                  to its spec cell for cell
component layer       ██████████  buttons, badges, the speed selector and
                                  letter-spacing, built, tested and wired into every
                                  existing call site the mock specifies one for
                                  (2026-08-24) — see its own section below
app shell + rail      ██████████  done, and re-measured against the mock's own CSS
                                  (2026-08-24): eased width curve, a separate label-
                                  fade curve, clipped labels, corrected geometry
ignition              ██████████  done
the headline lane     ██████████  done: three arm columns and three charts
the research page     ██████████  done, and rebuilt 2026-08-24 against the owner's
                                  feedback ledger: it is the LAUNCH page now, its fusion
                                  diagrams genuinely animate, its duplicated spread
                                  section is gone, its wins/loses lists are animated
                                  badges carrying derived figures, and both of its
                                  recorded edge-inset failures are fixed
step-time noise       ██████████  done, every line wobbles inside its measured band
four stub pages       ██░░░░░░░░  styled placeholders naming their planned contents
```

187 tests pass. The count reached 187 at the component layer landing (2026-08-24), up from 164 before it, and **re-measured at 187 after the typeface swap** — `cargo test -p blaze-gui`, 187 passed, 0 failed, exit 0, run fresh against `d3b9eec`: the swap changed metrics rather than assertions, and no test was relaxed to absorb it. The jump from 164 was 20 new tests across the four component modules, plus a handful from concurrent work on the layout inspector and the screenshot instrument that landed the same day. It includes six tests that drive synthetic pointer presses through the real widget tree to prove a rail click changes the page and a transport click reaches the lane, and a PNG-capture path (`capture_page_as_png`) with its own tests. `cargo build` at the workspace root succeeds with this crate in it. **This count is a snapshot rather than an invariant** — it has moved several times in one day already and will keep moving; a stale figure here should be re-measured with `cargo test -p blaze-gui` rather than trusted.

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
│  ├─ fonts/                       THE MOCK'S THREE FAMILIES, embedded with include_bytes!.
│  │                               Space Grotesk Bold + Medium (display), InterVariable
│  │                               (body, default instance = Regular), JetBrains Mono NL
│  │                               Regular + Bold (all numerics). All SIL OFL 1.1; ~5.7 MB.
│  │                               egui's own Ubuntu-Light and Hack stay behind them as
│  │                               fallbacks rather than being replaced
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
   │                               "flush against the edge" collides with nothing. ALSO
   │                               since 2026-08-24 (component layer): every collected
   │                               rect is intersected with its shape's own clip_rect,
   │                               so a painter clipped to truncate (the letter-spaced
   │                               label's bounded variant) is measured by what is
   │                               actually visible rather than by its full logical
   │                               extent; and a merge pass reassembles a letter-spaced
   │                               run's scattered single-glyph shapes back into one
   │                               string — spaces and `·` included — so `find()` and
   │                               every check built on it still see the whole phrase
   ├─ design_tokens.rs             every colour, type role and glyph. Pages import
   │                               from here and never define a colour of their own.
   │                               ALSO the fonts' only loader: `bundled_fonts()` is
   │                               where the five faces in assets/fonts/ are embedded
   │                               and registered, with egui's own faces appended last
   │                               as the fallback tail of each family
   ├─ draw_button.rs               THE COMPONENT LAYER, part 1 of 4. `.btn`/`.btn.primary`/
   │                               `.controls .btn` as one `draw_button(ui, label, kind)`.
   │                               The primary variant tessellates its own rounded rect
   │                               into a `Mesh` and colours each vertex by y, because
   │                               `RectShape` has no gradient primitive to ask for
   ├─ draw_badge.rs                THE COMPONENT LAYER, part 2 of 4. `.badge`: a bordered
   │                               capsule, `draw_badge(ui, text, tone)`. Previously not a
   │                               component at all — a bare `ui.label` where the mock
   │                               draws a pill
   ├─ draw_speed_selector.rs       THE COMPONENT LAYER, part 3 of 4. `.speed`: one bordered
   │                               container holding borderless segments,
   │                               `draw_speed_selector(ui, options, selected)`. Replaces
   │                               three independent `ui.selectable_label` calls that
   │                               shared no border
   ├─ draw_letter_spaced_label.rs  THE COMPONENT LAYER, part 4 of 4. Stands in for CSS
   │                               `letter-spacing`, which egui has no primitive for, by
   │                               painting a string glyph by glyph with extra advance.
   │                               `draw_letter_spaced_label`/`_bounded`, `em_spacing`,
   │                               and the lower-level `draw_letter_spaced_text` a page
   │                               can call directly from an existing `Painter`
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
   ├─ render_research_page.rs      the landing page, and the page the app LAUNCHES on.
   │                               Returns the page a call to action asked for; the shell
   │                               owns routing. Two-column blocks stack below 980pt of
   │                               content width. Its verdict columns ("Blaze wins when"
   │                               / "loses when") are animated badges whose every figure
   │                               is derived through `RaceModel`, never written
   ├─ render_stub_page.rs          the four placeholders
   ├─ draw_diverging_bars.rs       bars anchored at zero: right for a gain, left for a
   │                               loss, at equal weight. Linear or signed-logarithmic,
   │                               because +1411% and -4.2% cannot share a linear axis
   ├─ draw_fusion_concept_panels.rs
   │                               the three looping op-block diagrams that say what
   │                               fusion IS: nine fixed-size squares, left-aligned, at
   │                               the mock's own 20x18. Everything that moves is a pure
   │                               function of the clock -- `heat_at` (a block's fade,
   │                               NOT a lit/cold boolean), `sweep_at` (full fusion's
   │                               travelling line) and `gaps_at` (the reshuffle's slide,
   │                               on the mock's own .55s curve). The intermediate panel
   │                               reshuffles to a different legal partition on each loop,
   │                               because the point is that it is a space rather than a
   │                               third setting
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

Permanent for the whole redesign fleet, per the owner's standing instruction: nothing in this crate may open a visible window, steal focus, or appear in the dock, on a machine in active personal use. `--screenshot` is built to that contract rather than around it. `egui_kittest::wgpu::WgpuTestRenderer` builds its `wgpu::Device` through `WgpuSetupCreateNew::without_display_handle()` — no surface is ever requested, and adapter selection is sorted to prefer a software rasteriser over any GPU (read directly from `egui_kittest-0.36.1/src/wgpu.rs` at the pinned version, not assumed from its name). Nothing in `capture_page_as_png.rs`, or in anything it calls, constructs a winit event loop or invokes `eframe::run_native` — the only place in this crate that does either is `main.rs`'s window entry point, which `--screenshot` never reaches. **The evidence for that is structural, and the test named after it proves less than its name suggests.** `capture_page_as_png::tests::capturing_a_page_opens_no_window` calls `capture` and asserts the returned image's dimensions: it proves the offscreen path runs and produces pixels, not that a window is unreachable. An independent review found the module doc claiming it asserted the absence of any `winit` symbol from the call graph, which it never did; that claim is now corrected at the source. What actually holds the guarantee is the dependency shape (`egui_kittest` built without its `eframe` feature, so `setup_eframe` is not compiled in), the surface-free device creation above, and the fact that `eframe::run_native` is reachable from exactly one place in the crate.

That one place is why this section gained a second guard. **`--screenshot` used to be selected by whether its *value parsed*, not by whether the flag was *present*** — uniquely among this binary's modes. A trailing `--screenshot`, or a fleet script whose page variable expanded to nothing, produced `None`, fell past every remaining branch, and reached `run_native`, opening a window on a machine in active personal use. `--layout-report` and `--headless` were always presence-triggered and were never exposed to it. Presence now decides all three, and `every_windowless_mode_is_chosen_by_a_flags_presence_not_by_its_value_parsing` pins the argument shape. Every malformed invocation exits 2: missing page value, unknown page, bad `--size`, bad `--frame`.

---

## The component layer — the contract for page agents

**Pages compose these. A page does not hand-draw a rounded rectangle, a bare `ui.button`, or a manually-spaced string.** That is the whole rule this section exists to state: every visual primitive the mock's CSS names as a reusable class (`.btn`, `.badge`, `.speed`, and anything using `letter-spacing`) now has exactly one Rust function that draws it, and a page redesign reaches for that function rather than reimplementing the mock's CSS by hand a second time. `design_tokens.rs` remains the rule for colour; this layer is the equivalent rule for these four shapes.

Landed 2026-08-24, migrating every existing call site the mock specifies a component for: the research page's two calls to action, the lane's three arm-column badges and title labels, the lane's transport row (Pause/Restart/speed), the lane's three chart headers, and the rail's wordmark. Two things were deliberately **not** touched, because they are page composition rather than component-layer work: page layout and page content (`render_stub_page.rs`'s four placeholders, the research page's card grid, the fusion-concept panels) are untouched, and the two known edge-inset gaps recorded below `Gaps` are still there on purpose.

### `draw_button.rs` — `draw_button(ui, label, kind) -> Response`

```rust
pub enum ButtonKind { Secondary, Primary, Compact }
pub fn draw_button(ui: &mut Ui, label: &str, kind: ButtonKind) -> egui::Response
```

- `Secondary` — `.btn`: panel fill, hairline border that brightens to Blaze on hover, `TEXT`-coloured label. The default for anything that is not the one call to action a page most wants pressed.
- `Primary` — `.btn.primary`: the vertical orange gradient (`BUTTON_PRIMARY_TOP` → `BUTTON_PRIMARY_BOTTOM`), transparent border, near-black bold text (`BUTTON_PRIMARY_TEXT`), plus an approximated hover glow. Reserve it for exactly one button per page-level decision — the mock never uses two on the same row.
- `Compact` — `.controls .btn`: the same bordered treatment as `Secondary` at the transport row's tighter padding (`7px 14px`, `12.5px`).

Returns a real `egui::Response`; read `.clicked()` exactly as from `ui.button()`. The primary variant's gradient is a tessellated `Mesh`, not a `RectShape` — `egui::RectShape` has no gradient primitive, so a solid-colour approximation is precisely the "the buttons all look weird" complaint surviving the port. The layout inspector's `collect()` reports an untextured `Mesh` as a `PlacedRect` (landed the same day by a reviewer pass), so a primary button is visible to the edge-inset and gutter laws exactly like any other card.

### `draw_badge.rs` — `draw_badge(ui, text, tone) -> Response`, `badge_size(ui, text) -> Vec2`

```rust
pub enum BadgeTone { Neutral, Blaze }
pub fn draw_badge(ui: &mut Ui, text: &str, tone: BadgeTone) -> egui::Response
pub fn badge_size(ui: &Ui, text: &str) -> egui::Vec2
```

A bordered capsule (`.badge`): 9.5pt mono, `2px 8px` padding, radius clamped to half the badge's own height so it stays a true capsule at any size rather than only at the one height `PILL_RADIUS` was measured against. `Neutral` is a hairline border with dim text; `Blaze` is a translucent-orange border with Blaze-coloured text, for whichever badge belongs to the adaptive column. `badge_size` returns the footprint without drawing, for a caller (`place_row_with_left_and_right::place_row`, for instance) that needs to reserve the space before the badge itself is drawn.

### `draw_speed_selector.rs` — `draw_speed_selector(ui, options, selected) -> Option<f64>`

```rust
pub fn draw_speed_selector(ui: &mut Ui, options: &[(f64, &str)], selected: f64) -> Option<f64>
```

One bordered container (`.speed`) holding borderless segments, rather than several independent buttons that happen to sit next to each other. `options` is `(value, label)` pairs in display order; returns `Some(value)` the frame a segment is clicked, `None` otherwise — the caller decides whether reselecting the already-active segment is a no-op. The selected segment gets `ACCENT_TINT_15` behind Blaze-coloured text; every other segment is transparent with muted text. **Known simplification**, recorded in the module doc: the container's rounded corners are not used to clip the selected segment's fill, so a fill on the outermost segment can draw a sliver past the corner — invisible at `BUTTON_RADIUS`'s 8pt, and not worth a general rounded-clip primitive for one component.

### `draw_letter_spaced_label.rs` — the CSS `letter-spacing` stand-in

```rust
pub fn em_spacing(font_size: f32, em: f32) -> f32
pub fn draw_letter_spaced_label(ui: &mut Ui, text: &str, font: FontId, colour: Color32, extra_spacing: f32) -> egui::Response
pub fn draw_letter_spaced_label_bounded(ui: &mut Ui, text: &str, font: FontId, colour: Color32, extra_spacing: f32, max_width: f32) -> egui::Response
pub fn draw_letter_spaced_text(painter: &Painter, pos: Pos2, anchor: Align2, text: &str, font: FontId, colour: Color32, extra_spacing: f32) -> f32
pub fn letter_spaced_width(painter: &Painter, text: &str, font: FontId, extra_spacing: f32) -> f32
```

egui has no `letter-spacing` primitive, so this draws a string one glyph at a time with `extra_spacing` points of extra advance after each — `em_spacing(font_size, em)` converts the mock's `.22em`/`.14em`/`.08em`/`.05em` values into a point figure at whatever size the caller is drawing.

- **`draw_letter_spaced_label`** — the default. Reserves and paints its full natural width, exactly like `ui.label` for an ordinary string. Use this unless the label sits in a row that is genuinely narrower than the label could need.
- **`draw_letter_spaced_label_bounded`** — truncates to `max_width` rather than reserving its natural width. **A letter-spaced run cannot wrap the way a plain `ui.label` would**, so a label wider than its row will paint over whatever comes after it unless it is bounded — the lane's arm-column title does exactly that against its own badge at the narrowest supported window (1080×720, rail open), and this is the fix. Pass a real, already-known numeric bound (`inner - badge_width - gap`, mirroring whatever layout arithmetic placed the label), never `ui.max_rect()` — inside an auto-growing `Layout::top_down` container `max_rect()` can report a not-yet-grown placeholder, and clipping to that erases the label instead of merely truncating it. That was tried first and is recorded in Traps below.
- **`draw_letter_spaced_text`** / **`letter_spaced_width`** — the primitives underneath both widgets, for a call site that already owns a `Painter` and a position (a chart header drawn with `painter.text`, for instance, rather than through a `Ui`). Both are already used this way in `draw_step_latency_chart.rs` and `draw_advantage_over_best_stock_chart.rs`.

**A letter-spaced label is reconstructable by the layout inspector, and that took a companion fix.** `draw_letter_spaced_text` paints each glyph as its own `Shape::Text`, which without help fragments a phrase like `"STOCK · FULL FUSION"` into nineteen one-character strings — invisible to `find()` and to every test built on it. Two things in `inspect_layout_geometry.rs` fix this, and a page agent using this component gets the fix for free: `collect()`'s flame-glyph filter now also requires a small row height, so a `·` that is genuinely part of a label (this project's own `GLYPH_SEP`) survives instead of being dropped as flame decoration; and a merge pass (`merge_letter_spaced_runs`) walks the surviving single-character shapes in reading order and reassembles them, inserting a literal space wherever the gap between two glyphs is consistent with a skipped space character rather than ordinary letter-spacing. Nothing about this is opt-in — any future letter-spaced label is reconstructed the same way automatically.

---

## The landing page, as rebuilt on the owner's ledger

The app opens here. Six things about it are decisions rather than details, and each one reverses something the first port did.

**The fusion diagrams are nine fixed-size squares, and everything that moves is a pure function of the clock.** The first port drew one stretched rectangle per kernel and asked a boolean question of each ("is the pulse on it?"), so a block was either fully orange or fully cold and the change happened between two frames. That is what the owner reported as the panels not animating: they did change, instantaneously. Three functions now carry the motion, all in `draw_fusion_concept_panels`:

```
heat_at(style, block, t)   a block's own fade, 0..=1. NoFusion attacks over 0.16s and
                           decays over 0.55s, so with a 0.3s pulse two neighbours are
                           always mid-crossfade and the light reads as travelling
sweep_at(t)                where full fusion's travelling line has got to, 0..=1
gaps_at(style, t)          the gap after each block, interpolated between the outgoing
                           and incoming partitions on the mock's own
                           cubic-bezier(.5,0,.2,1) over .55s -- the reshuffle SLIDES
```

Drawing one rectangle per *operation* rather than per *group* is what makes both possible: a welded kernel shows its seams, so full fusion reads as nine squares joined rather than as an anonymous bar, and a partition change moves the same nine squares instead of swapping in different ones.

**Full fusion's travelling line deliberately exceeds the mock.** The mock's own script lights `#f-full` once at startup and never touches it again; the only `@keyframes` in that file is the ember breathing. The owner's ledger asks for "the line travelling left to right through the welded squares" regardless, and it says something the static strip cannot: one kernel is one pass over the data where nine kernels are nine. Recorded here because the mock is otherwise the authority, and a later reader comparing the two will find a difference that is intentional.

**The page asks for a 16ms repaint while it is up.** The shell's idle cadence is 60ms, which is right for a breathing background and wrong for anything being watched: a 0.55s slide gets nine frames at that rate and stutters. The request lives in the page, so it stops when the page does.

**"No single rule survives all four" was removed rather than differentiated.** It drew the same four architectures the headline bars draw, in the same shape, immediately below them, and the owner named it as duplicated material. Nothing measured was lost: the four result cards carry every figure it plotted. What went with it is `fusion_worth_rows` and `BarScale::SignedLogarithmic`'s only call site on this page.

**Every figure in the verdict columns is derived, and the previous copy is why that matters.** It asserted the A/B costs "2x to 12x Blaze's fee" and that the crossover is "seconds to minutes on everything measured". Neither was computed; both were transcribed from the mockup. The second was also **false**: three of the four architectures have no crossover at all against a correct guess, so a figure summarising "everything measured" was quoting architectures with no such number. Both now come out of `RaceModel`, and `no_figure_in_the_verdict_columns_is_written_rather_than_measured` proves it by editing the data and asserting the strings move.

**The verdict badges breathe, and the reason is a defect worth keeping written down.** The first version of that animation was a staggered reveal: each entry rising in shortly after the one above it. It was correct, tested, and had never once been seen. `time` on this page is the app's absolute clock rather than a per-page one, so the reveal ran in the first half second of the process, and the ignition overlay covers the whole window for 3.4 seconds. The curtain lifted on a finished animation every time. The entries now also breathe on a slow phase-staggered opacity cycle, which is visible whenever the page is, and `the_badges_keep_moving_after_the_ignition_overlay_has_cleared` samples only after 3.4s so the same mistake cannot come back. **The general form: an animation keyed to app-absolute time plays once, at launch, behind the ignition. Anything meant to be seen has to still be moving after the curtain lifts.**

**Hover is real everywhere the mock has it.** Result cards warm their border through `card_warm` and lift 2pt, height-neutrally, so nothing below them moves as a pointer travels along the row. A hovered bar swaps its annotation for the exact seconds behind the percentage, in place, rather than raising a tooltip that would cover the neighbouring bars the hovered one is being compared against.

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
- **egui's bundled fonts do not contain `★ ✂ ✓ ✗ ⚙`.** They render as empty boxes. The mockup this app is ported from uses all five. `design_tokens::verified_glyphs` and its tests are the guard; every glyph there was checked against the Hack cmap. **The 2026-08-24 typeface swap did not invalidate that check, and only because Hack was kept** — the five bundled faces were added *in front of* egui's own rather than replacing them, so the glyph set the app can draw only grew, and a check that passed against Hack still passes. Had Hack been dropped, every one of these verifications would have become unfounded in silence; see the fallback-chain row in Decisions.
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

  **What this proved, the moment it ran on the real app rather than on synthetic tests:** the lane's third arm column sits at 0pt from the right window edge at every one of the four size/rail combinations this crate supports — the exact defect reported, reproduced and pinned as a regression test (`the_lane_reports_exactly_the_known_right_edge_defect_and_nothing_else_new`). It also found a second, independent instance of the same class on the research page, **which this entry used to attribute to the "no single rule survives all four" bar-magnitude grid and which turned out to be the four result cards above it**. The Gaps section below owns that one's measured figures, its real cause and its fix (landed 2026-08-24); it is no longer an open finding. The lane's own finding is still unfixed here, and deliberately: fixing it would have destroyed the evidence that the law works, and it belongs to the lane's redesign pass.

  **The misattribution is the transferable part.** A geometry report names a *rectangle*, never a section. Turning `x=1164..1436 y=550..664` into "the magnitude-bar grid" is an inference, it was made once and then restated in two places as though it were the measurement, and it survived for as long as nobody read the coordinates back against the page. Read the rectangle back before naming a widget in a finding.
- **The layout instrument collected `Shape::Rect` and `Shape::Text` and silently ignored `Shape::Mesh`, so every gradient component was invisible to every geometry law at once.** Found by an independent review while the component layer was landing (2026-08-24), and it is a present defect rather than a predicted one. The chain is short and each link is individually reasonable: a gradient fill cannot be a `RectShape`, so the mock's primary button had to become a tessellated `Mesh`; `collect()` had no `Mesh` arm; so a primary button was absent from the collected geometry entirely. Not merely unchecked by the new edge-inset law — absent from the **off-screen and overlap checks that already existed**, simultaneously. **A gradient button could have sat half outside the window with every page reporting clean.** Fixed by collecting an untextured `Mesh` as a `PlacedRect` from its own bounding box. The general property worth carrying past this one component: an instrument that enumerates shape *kinds* fails silently the moment the app draws a kind it was never taught, and the failure looks exactly like a clean report. Any future primitive — a path, a textured mesh — needs a `collect()` arm in the same change that introduces it.
- **A letter-spaced label fragments into one `Shape::Text` per glyph, and two pre-existing filters in the layout instrument silently ate the fragments.** Building `draw_letter_spaced_text` (2026-08-24) exposed this in two separate ways, both against the exact string the acceptance tests search for, `"STOCK · FULL FUSION"`. First: `collect()`'s flame-glyph filter drops any single character that is both alone and a member of `FLAME_GLYPHS` — and `·` is `GLYPH_SEP`, this project's separator, used constantly in real copy. Filtering by *identity* alone conflated "this is a flame decoration cell" with "this is a punctuation character in a real label," so the `·` in every letter-spaced label that used one was silently dropped. Fixed by also requiring a small row height (`< 8.0`pt) — the flame paints its cells at `cell_h * 1.4`, a few points at most, and no real UI text runs that small. Second: a space character paints nothing, so its `Shape::Text` content trims to `""` and `collect()` drops it before it is ever recorded — meaning the gap where a space belongs is simply *missing* from the collected shapes, not merely invisible. `merge_letter_spaced_runs` reconstructs it from the gap's own size: a gap consistent with one glyph's own letter-spacing joins with nothing inserted, a wider gap (consistent with a dropped space's advance plus letter-spacing on both sides) joins with a literal `' '` inserted, and anything wider than that ends the run. Both fixes are general rather than aimed at `·` or at this one label — any future letter-spaced run using a `FLAME_GLYPHS` character or a space reconstructs correctly with no further work.
- **A painter's `clip_rect` and a shape's own logical rect are different things, and the layout instrument used to only ever look at the second.** `draw_letter_spaced_label_bounded` truncates an overlong label by intersecting its painter's clip with a real bound — but `Shape::Text::pos` plus `galley.size()` still reports the glyph's *full* untruncated extent regardless of whether most of it was ever rasterised. `collect()` ignored the `ClippedShape`'s own `clip_rect` entirely, so a truncated label was measured (for overlap, for off-screen, for everything) as if the truncation had never happened — the very defect the bounded variant exists to prevent, invisible to the one instrument built to catch it. Fixed by intersecting every collected text rect with its shape's `clip_rect` before storing it, which is a strictly more correct general behaviour: every check downstream now reasons about what is genuinely visible, not what a shape's geometry merely claims to cover.
- **`ui.max_rect()` is a layout bound, not a "what actually fits here" answer, and clipping to it can erase content instead of truncating it.** The first attempt at the previous trap's fix clipped every letter-spaced label to `ui.max_rect()` unconditionally. That is correct inside `place_row`'s `scope_builder`, which sets a concrete, already-resolved `max_rect`, but wrong inside `render_research_page::column`'s auto-growing `Layout::top_down` container (`allocate_ui_with_layout(Vec2::new(width, 0.0), ...)`): queried before any content has grown it, `max_rect()` there reports a placeholder far smaller than the column's real width, and clipping to it deleted the landing page's kicker entirely rather than merely truncating a too-wide label. The fix was to stop inferring a bound from the `Ui` at all — `draw_letter_spaced_label_bounded` takes a plain `f32` the caller already knows, computed from the same arithmetic that placed the label in the first place (`inner - badge_width - gap`), and the unbounded `draw_letter_spaced_label` (used everywhere a label is not fighting a neighbour for space) never clips at all.
- **A hardcoded `clamp(min, max)` floor is a claim that the container is always at least that big, and the offscreen instrument's own smoke test exists specifically to violate that claim.** `draw_plan_strip`'s `strip_width` was `.clamp(24.0, inner)`, which panics the instant `inner` drops below 24pt. `capture_page_as_png`'s own `capturing_a_page_opens_no_window` test renders the lane at 320×240 — a size nothing in the app is meant to look good at, but one the offscreen path must survive without crashing — and at that size three arm columns leave `inner` under 24pt. The badge component's own padding (unrelated to the clamp) was what tipped an already-marginal number over the edge. Fixed by deriving the clamp's own lower bound from `inner` (`24.0.min(inner)`) rather than asserting it as a constant, so the floor can never exceed the ceiling it is paired with.

- **Every hardcoded height reserve in the app was a claim about a font, and swapping the faces called all of them in at once.** The typeface swap (2026-08-24) broke the lane in three separate places, and not one of them was a font bug — each was a literal that had silently encoded Ubuntu-Light's metrics. This is the vertical twin of the legend-width trap above, and it fired three times in one change:
  - `CONTROLS_HEIGHT: f32 = 40.0` and a `place_row(ui, …, 30.0, …)` reserved what the transport row *used to* cost. Now derived from `draw_button::button_height`, which measures the real font's row height plus the kind's own padding.
  - The chart card's legend row reserved a literal `18.0`. At JetBrains Mono 11pt that under-reserves, the row grew, the card grew with it, and the transport row was pushed **off the bottom** of a 1080x720 window with the rail open. Now measured from the font.
  - `nice_tick_step(y_max, 4.0)` asked for four y ticks unconditionally, which is a claim that the plot is tall enough to draw four labels without them touching. At 1080x720 rail-open it is not: `"0 s"` and `"10 s"` were drawn on top of each other. The count is now derived from the plot's own height and the label's row height, which is the correct behaviour for any font and any window rather than a literal re-tuned until one case passed.

  **The deeper finding is that the arm columns grew on content, not on chrome.** Inter is wider than Ubuntu-Light, so at the narrowest supported window the three column descriptions wrap to more lines, and the arm-column card rendered **366pt against the 300pt `COLUMN_HEIGHT` claimed** — pure text reflow. That is why the fix is `log_height`, derived from the window's own budget: the log pane is the lane's only genuinely elastic row (everything else is one line of real content whose height the fonts decide, while the log is a scrolling tail where two fewer lines cost nothing), so it is what absorbs a short window. It evaluates to the mock's full 140pt at 1440x920 and only starts giving ground below roughly 820pt of content height. **The general rule: a reserved dimension that is not measured from the font is a latent break waiting for the next typeface, and it fails by pushing content off-screen rather than by erroring.**

---

## Findings

- **A physically honest cumulative wobble is invisible, and that is not a bug to fix by exaggerating it.** Cumulative time is a running total, so a walk of 400 steps each varying by attention's measured 0.46% deviates from its own straight line by about 1.6 ms. Measured headless: max drawn-versus-exact deviation 0.0016 s over 400 steps. On a 17-second axis in a 379pt chart that is 0.036pt, which is a thirtieth of a pixel. The cumulative lines therefore *are* walks and still read as straight, correctly. Per-step latency is where the same variation appears at full amplitude, which is why `draw_step_latency_chart` exists rather than the wobble being scaled up until it showed. Scaling it up would have meant drawing variability the machine never had, on the one project whose whole argument is that you measure instead of guessing.

## Decisions, with what they beat

| Decision | Why | What would reverse it |
|---|---|---|
| Arithmetic simulator, never a runner | Three arms cannot race simultaneously on one GPU, and the app exists to showcase a proven result rather than re-prove it | Nothing. Settled in the root `CLAUDE.md` |
| The app opens on the landing page, not the headline lane | **Reversed 2026-08-24 on the owner's explicit instruction**, which is exactly the revival condition the previous entry recorded: he judged the landing page the stronger opening. The landing page is the abstract and ends in the call to action that opens the lane, so a viewer reaches the demonstration having been told what it demonstrates. The launch page is `run_app_shell::LAUNCH_PAGE`, exposed as a constant rather than restated, because two screenshot tests capture the ignition overlay against whatever page sits underneath and would otherwise pin the default by accident | The owner deciding the lane is the stronger opening again |
| The title, shape and simulation note sit on **two** rows | Measured: they need about 1420pt against 1384pt of usable width, so the right-aligned note drew over the shape text | A shorter note, or a wider minimum window |
| The second chart is `best_stock_time - blaze_time`, one line | It replaces a rejected "gap behind the leader" design that drew all three arms as distance behind whichever was ahead, pinning the leader at zero and making a change of leader look like two lines swapping for no reason | Nothing. The rejected design measured the wrong thing |
| The capture runs on `egui_kittest`'s offscreen `wgpu` renderer, driven by hand rather than through its own `Harness` | Three routes were ranked before any code was written — `egui_kittest` first, raw offscreen `wgpu` second, a CPU rasteriser third — and the first held: `egui_kittest` 0.36.1 exists at the exact `egui` 0.36 pin already in this workspace and built against the existing lockfile with no new major dependency. Its own `Harness` was then rejected on a second reading: `Harness::from_builder` disables `style.animation_time` globally and runs an implicit settling loop before the caller gets control, and both fight the one thing `--frame N` exists to guarantee — deterministic `RawInput::time`/`predicted_dt` under this module's own control, frame by frame. `WgpuTestRenderer` is used as the rendering backend only, around a manual loop mirroring `inspect_layout_geometry::snapshot`'s proven shape | `Harness` gaining a way to surrender frame timing to its caller, which would remove the reason to drive the renderer directly. The two lower-ranked routes revive only if `egui_kittest` stops tracking the `egui` pin |
| `MIN_EDGE_INSET` is 20pt, the tightest inset the mock uses anywhere, rather than the lane's own 34pt | A law set at the most generous inset in the design fires on faithful geometry at narrow widths and buries the real defect under false positives. Setting the floor at the tightest real value means a violation is unambiguous: nothing in the approved design is that close to an edge. A test asserts the relationship — the floor may never exceed a real inset in the mock — so tightening one without the other cannot pass silently | The mock's own tightest inset changing, which would move the floor with it rather than independently |
| `--always-on-top` was added and removed | Added to make screenshots work; it never produced a usable capture, and the layout report made it pointless | Nothing |
| `design/flame/` is the flame's canonical spec, and iteration happens in the lab before the port | The spec is a working program, not a description: `flame-lab.html` runs the approved engine in a browser in seconds, where the Rust port needs a build and a window. Eleven versions were needed to find this flame and most were rejected on sight | Nothing. Changing the flame means changing the lab first, checking it in a browser, then regenerating `assets/flame_lab_reference_frames.txt` and re-porting |
| The corpus ships as plain text rather than as a binary blob or generated Rust | 347 KB either way once it is in the binary, and text diffs sanely, can be eyeballed, and carries its own regeneration command in its header. A binary blob buys about 170 KB and costs the ability to read it | The corpus growing by an order of magnitude, or the parse showing up in a startup profile. It currently does not: the whole model build is 20ms in release |
| The eigen decomposition is computed at startup rather than committed | It is 20ms once per process, shared by both flames through a `OnceLock`. Committing derived eigenvectors would add a second artefact that can silently disagree with the corpus it came from | The build cost reaching a point where it is visible on the ignition screen |
| The flame keeps the caller's grid, so the ignition body is about 9% wider than the lab's | The corpus is portrait at 38:56 and the ignition grid is square. Correcting it means changing the caller's grid, which moves the wordmark and everything under it, and the brief for this change was the flame alone | Someone deciding the ignition screen's proportions are worth re-laying out |
| ~~egui's built-in monospace rather than a bundled JetBrains Mono~~ **REVERSED 2026-08-24: the mock's three families are bundled** | The original reasoning was sound and its stated revival condition never fired: Hack carries every glyph the app draws, so no *glyph* was ever missing. What the condition failed to anticipate was **weight**. The mock sets Space Grotesk 700 for headings, and egui cannot synthesise a weight it has no face for — so every heading the mock rendered bold rendered Ubuntu-**Light** here, which is a large share of the owner's "a lot of the actual designing seems like it didn't make it in". A missing weight is as visible as a missing glyph and the old condition could not see it. Bundled before the page-redesign fleet ran rather than after, because a typeface moves every text metric at once: one table now, or four separately-broken pages later | Nothing. The faces are the design authority's own, and the bundled fallbacks stay behind them so no glyph regressed |
| egui's bundled faces stay as the **last** entry in every family rather than being replaced | A `FontFamily` is a fallback chain tried in order, so leaving Ubuntu-Light behind Inter and Hack behind JetBrains Mono means a glyph the new faces happen to lack still renders instead of becoming a tofu box. This mattered concretely: the whole glyph-verification apparatus in `design_tokens.rs` was built against **Hack's** cmap, and dropping Hack would have invalidated every one of those checks silently | Nothing; a fallback chain costs only the bytes already in the binary |
| The JetBrains Mono **NL (no-ligatures)** cut, not the standard one | This is the face every number, log line and axis label is drawn in. Standard JetBrains Mono substitutes ligatures for pairs like `->` and `!=`, merging two characters into one glyph and changing what the layout instrument measures. Numerals are identical in both cuts, so NL removes a class of measurement surprise at no cost to anything the app actually wanted | A deliberate decision to show ligatures in the log panes, which would mean re-checking the letter-spacing component and the run-reconstruction pass against them |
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
| The primary button's gradient is a tessellated `Mesh`, coloured per-vertex by `y` | `egui::RectShape` fills with one solid `Color32`; there is no gradient primitive to ask for. Fan triangulation from the rounded rect's centroid, with every vertex (including the centroid) coloured by the same `y`-affine function, produces an *exact* linear gradient rather than a banded approximation, because an affine function commutes with the barycentric interpolation a rasteriser uses inside a triangle | egui gaining a native gradient shape |
| The speed selector does not clip its selected-segment fill to the container's rounded corners | The visible difference is under a point at `BUTTON_RADIUS`'s 8pt, and building a general rounded-clip primitive for one component's cosmetic sliver was not worth it | A future component that needs rounded clipping for a reason that actually shows, at which point building the primitive once serves both |
| `draw_letter_spaced_label_bounded` takes an explicit `f32` bound rather than inferring one from `ui.max_rect()` | `ui.max_rect()` inside an auto-growing `Layout::top_down` container can report a not-yet-grown placeholder rather than the column's real width; clipping to it deleted the landing page's kicker outright instead of truncating an overlong label. A number the caller already computed cannot lie about the container's own layout state the way a queried `Ui` method can | egui exposing a reliably-settled `max_rect()` inside an auto-growing container, which would remove the need for callers to compute their own bound |
| `collect()`'s flame-glyph filter gained a row-height floor | Filtering a `FLAME_GLYPHS` character by identity alone silently dropped every `·` in a real label (`GLYPH_SEP`, used constantly) as if it were flame decoration. The flame paints at a few points at most; no real UI text does, so size is a reliable second signal where identity alone was not | The flame ever being drawn at a size close to real UI text, which nothing in this app's design calls for |
| Every collected text rect is intersected with its shape's own `clip_rect` | A painter clipped to truncate (the bounded letter-spaced label) still emits a shape carrying its *full* logical extent; without the intersection, the layout instrument measured what a shape claimed to cover rather than what actually reached the screen — invisible truncation, exactly the case the bounded variant exists to make visible | Nothing; this is a strictly more correct default for any future clipped painter, not a special case for one component |
| `merge_letter_spaced_runs` infers a skipped space from gap size, in two tiers, rather than trying to make the space glyph itself survive `collect()` | A space paints nothing, so its content trims to empty and it is dropped before it is ever a `PlacedText` — there is no shape left to "make survive." The gap it leaves behind is real information: it is reliably wider than an ordinary letter-spacing gap and narrower than the distance between two genuinely unrelated pieces of UI (this app never places two such things closer than about a word apart on one row), which is what makes the two-tier threshold safe | A UI pattern that legitimately places two unrelated single-character shapes within one glyph's width of each other on the same row — nothing in this app does |

---

## Gaps, and what is deliberately not done

- **The typeface gap is CLOSED as of 2026-08-24 — the mock's three families are bundled.** This bullet used to record it as the fleet's most valuable open decision; it was taken, before the page fleet ran, on the argument that it is one table today and four broken pages later. What remains open is one role, `body_strong`, described below.

  `assets/fonts/` carries five faces, all **SIL Open Font License 1.1**: `SpaceGrotesk-Bold.ttf` and `SpaceGrotesk-Medium.ttf` (Space Grotesk v2.0.0), `InterVariable.ttf` (Inter v4.1), and `JetBrainsMonoNL-Regular.ttf` / `-Bold.ttf` (JetBrains Mono, the **NL / no-ligatures** cut). They are `include_bytes!`-embedded so the binary stays cwd-independent, exactly as `measured_rates.json` is, and they cost about 5.7 MB.

  **The NL cut is deliberate.** This is the font every number, log line and axis label is drawn in, and standard JetBrains Mono substitutes ligatures for pairs like `->` and `!=` — which merges two characters into one glyph and changes what the layout instrument measures. Numerals are identical either way, so the ligature-free cut costs nothing this app wanted and removes a class of measurement surprise.

  **Acquisition, recorded so nobody re-fights it.** Google's `css2` endpoint returns TTF only when **no** User-Agent header is sent — a desktop UA gets woff2, which `ab_glyph` cannot read — and it begins serving a bot interstitial after a few requests. The upstream GitHub raw URLs were blocked outright. What worked was the **jsdelivr mirror of the official repositories** for Space Grotesk and Inter, and a copy out of the machine's own `~/Library/Fonts` for JetBrains Mono. The faces are copied into the crate rather than referenced from a user font directory, so a clone builds on any machine.

- **`body_strong` renders at Regular, and it is the one role the bundle cannot serve.** Inter ships here as a variable font, and `ab_glyph` instantiates a variable font at its **default instance** with no axis control — so `InterVariable.ttf` supplies Regular and nothing heavier, with no static SemiBold bundled to fall back to. The mock's `.hero p b` is `font-weight:600`. The practical loss is small because the mock does not carry that emphasis on weight alone: `.hero p` is `var(--muted)` while `.hero p b` is *also* `var(--text)`, so the brightness step survives intact and does most of the work. Call sites should keep pairing `body_strong` with `TEXT` against a `MUTED` paragraph rather than relying on weight. Closing it properly means bundling a static Inter SemiBold and giving it a named family — a one-face edit to `design_tokens::bundled_fonts`.

- **Captures render at 1x while the shipped window is Retina 2x.** `pixels_per_point` is set nowhere in the crate, so `--screenshot` rasterises at one device pixel per point. Layout is faithful and the comparison against a headless-Chrome capture of the mock is like-for-like (that too is 1x at a 1440x920 window). What is *not* represented is the density the owner actually sees: hairline borders, letter-spacing and small-type weight all resolve finer on his display than in these PNGs. Judge geometry and colour from a capture; do not conclude a 1pt border looks wrong from one. A `--scale` flag is the obvious fix and is not built.

- **One figure in commit `628788a`'s body overstates its own finding, and the correction in `7e8e07c` has since gone stale in its turn.** `628788a` says the research page's CNN card "sits 2pt from the right edge at 1080 width regardless of rail state". Re-measured: at the shipped minimum `1080x720` the law reports **clean, exit 0, both rail states** — the card is below the fold and the report's default height never draws it, so the 2pt figure needs a height of `1200` or more to reproduce at all. That much `7e8e07c` already corrected. What `7e8e07c` then asserted — that the 8pt inset at `1440x920 --rail-open` "reproduces exactly" — was true when written and is no longer: the same invocation now reports **4pt**. Both commits are immutable, so the live figures live in the bullet below and this entry exists only to stop someone trusting either commit body's number.

- **The lane's third arm column is flush against the right window edge, at every supported size and rail state.** Caught by the edge-inset law landed 2026-08-24 (see Traps), reproduced as `inspect_layout_geometry::tests::the_lane_reports_exactly_the_known_right_edge_defect_and_nothing_else_new`. `--layout-report --page lane` now exits 1 on this alone. This is the owner's own reported defect ("Blaze adaptive touching the right side border") and is left unfixed on purpose: the fix belongs to the lane's page-redesign pass, not to the instrument that found it, and fixing it here would have removed the evidence that the new law actually catches something.
- **CLOSED 2026-08-24: the research page's edge-inset defect is fixed, and it was never the section this bullet used to blame.** The rect the law named was reported here as the four-way magnitude-bar grid under "no single rule survives all four". It was not. Reading the reported rectangle back against the page (`x=1164..1436 y=550..664` at 1440x920 rail-open) puts it in the **four result cards**, which sit above that section and are a different widget entirely. Both the Traps entry and this bullet had carried the wrong owner since the law landed, which is worth noting as a class: a geometry report names a *rectangle*, and attributing it to a *section* is an inference that nobody had checked.

  The measured figures before the fix, reproduced against `109d198` at all six combinations, matching what this bullet recorded:

  ```
  size        rail closed   rail open
  1080x720    clean         clean          the cards are below the fold at this height
  1080x1200   2pt           2pt
  1440x920    clean         4pt
  ```

  **The cause was the recorded legend-row trap in a second location**, not the trailing-margin mechanism this bullet previously guessed at. `draw_result_cards` places three explicit `CARD_GAP`s and derives its four card widths from the content total, while egui inserts `item_spacing.x` between *every* adjacent pair on top of that. Seven items in the row means six unreserved insertions, roughly 30pt of surplus, and the surplus does not clip: it widens the row past its content column, so the rightmost card's right edge tracks out towards the window. That is also why it was rail- and height-dependent, and why a single-size check reported the page clean — the same accident that made `628788a`'s figure overstate what it had measured.

  Fixed by zeroing `item_spacing.x` in the two rows on this page that place their own gaps, so the reserved arithmetic is the whole truth. All six combinations now report clean, pinned by `inspect_layout_geometry::tests::the_research_pages_result_card_row_no_longer_reaches_the_window_edge`, which checks all three heights rather than the default one precisely because two of them were clean by accident.

  **The general property worth carrying**: any row that computes its children's widths from a total and places its own gaps must switch egui's automatic spacing off, or it is short by one spacing per boundary. This has now bitten three times in this crate (the chart legend, the result cards, and the hero's two-column split), and the failure is always the same shape — the container silently grows instead of the content clipping.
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
- **The arm-column title truncates at the narrowest supported window.** At 1080×720 with the rail expanded, "BLAZE · ADAPTIVE" clips to "BLAZE · ADAPTI" against its own badge — visible in `unit3-after/lane-1080x720-railopen.png` in the session scratchpad. `draw_letter_spaced_label_bounded` truncates rather than overlapping, which is the correct failure mode, but truncation mid-word is still a rough edge at the app's absolute floor size. Not fixed here because doing so would mean shrinking the badge, the title's own font, or the column proportions — page composition, out of this pass's scope. The bound is computed once in `render_lane_cockpit::draw_one_column` and is the first thing to revisit.
- **The lane's two lower charts collapse to almost nothing at 1080×720 with the rail open.** Observed in the typeface swap's own capture pass (`d3b9eec`) and recorded here because it is the one finding from that pass with no other home. It is deliberately logged as **observed rather than attributed**: whether the swap caused it or merely revealed something already true was never established, and the honest reading is that the lane has no vertical slack at its floor size — the same fact the "no spare row" trap records — so any row that grows takes its space from the charts. Do not repeat a cause for this without measuring one. It belongs to the lane's page-redesign pass, alongside the title truncation above, which is visible at the same size.

- **Component-level visual fidelity against the mock was checked in this pass (2026-08-24); page-level composition was not, beyond what was already true.** Buttons, badges, the segmented speed control, the rail's easing and geometry, and letter-spacing were each compared against `design/gui-mock/blaze-gui-mockup.html`'s own CSS values and against rendered captures — see the component layer section above for what changed and why. Whether the *pages themselves* read as beautiful, beyond their components now being faithful, remains a human judgement nobody has made, unchanged from the line above.

## Place in the whole

A leaf. Nothing in the workspace depends on this crate, and it depends on nothing in the workspace. It reads numbers that `blaze-bench` and `blaze-core` produced, but it reads them from a committed JSON file rather than from those crates, which is what keeps the Burn dependency at zero and lets the app run on a machine with no GPU and no Burn checkout.

The root `CLAUDE.md` owns every measured result and the design record that produced this crate; `crates/CLAUDE.md` owns the boundary between the workspace members.
