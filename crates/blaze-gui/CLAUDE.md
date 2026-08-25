# blaze-gui — the interactive research platform

A stranger clones Blaze, runs one command, and watches three training arms race. **Nothing here runs on a GPU.** Every number is arithmetic replayed from rates the project already measured, which is what lets three arms "run" at once, at 25x speed, with a pause button.

```
cargo run -p blaze-gui --release
```

This crate has **zero Burn dependencies** and must keep them. It depends on `eframe`, `egui`, `serde`, `serde_json`, `egui_kittest` and `image`, and nothing else. The three bundled typefaces are **assets, not dependencies** — `assets/fonts/`, embedded with `include_bytes!`, all SIL Open Font License 1.1 (Space Grotesk v2.0.0, Inter v4.1, JetBrains Mono NL). `cargo tree -p blaze-gui | grep -i burn` returning nothing is a standing check. The last two *dependencies* — `egui_kittest` and `image` — are the offscreen screenshot instrument's own: `egui_kittest`'s `wgpu` feature builds a `wgpu::Device` with no display handle and no surface (reusing the `wgpu` that `eframe`'s own `wgpu` feature already pulls in), and `image` is what turns its readback into a PNG on disk. Neither adds Burn to the tree, and both are already in the workspace lock via other members, so this cost no new dependency tree.

**`design/gui-mock/blaze-gui-mockup.html` is the design authority.** When this crate's rendered output and the mock disagree, the mock wins — every colour, radius, spacing value and CSS class this crate's `design_tokens.rs` and component layer carry was read directly out of that file's stylesheet, cited by its own CSS rule where it matters. `--screenshot` (below) is how a page redesign checks the two against each other without ever putting a window on screen.

---

## Current state, 2026-08-25

All six pages are fully built; `render_stub_page.rs` — the module every unbuilt page used to route through — no longer exists in the tree at all. The shared component layer (its own section below) landed 2026-08-24, after the pages themselves, and every existing bare `ui.button`/`ui.label` call site the mock specifies a real component for has been migrated onto it.

**This crate is FROZEN at 1.0.0** (`Cargo.toml` reads `version = "1.0.0"`, set by `6f1cffa` on 2026-08-25 with the rest of the workspace). The freeze is a decision rather than an assessment: the owner's call that day is that the public face of this research is the write-up on his personal website, **not this app**, so the version says the crate is finished at what it is — a working simulator over the measured rates — rather than that it is the deliverable. Nothing below is a queue any more; it is the record of what the frozen thing does. The one honest gap the freeze does not close is the last paragraph of this section's neighbour: no human has judged whether the result *looks* right, and no instrument here can.

**The 0.3.0 round closed 2026-08-25** and was the last feature round before that freeze: three phases — screenshot-driven bug fixes (`1cdcaa7`, `710d510`), foundations (`da6403a`, `d415797`, `4a9fe23`), and features (`5c08dc8`) — landed as one campaign against the owner's feedback ledger plus three isolated expert reviews. The feature round is the newest material this file carries: **the app answers the keyboard** (Space pauses whichever race the current page owns, R restarts it, `[`/`]` step the shared transport's speed, `1`–`6` jump to the six rail destinations, Escape skips ignition — one pass at the top of `run_app_shell`'s draw, every key consumed so nothing double-fires); **time is a coordinate rather than a resource** (click or drag the cumulative chart to seek the run to that step; a Jump-to-crossover button lands shortly before an overtake, offered only where one genuinely exists); **the flagship lane gained the workload picker it always needed** (`draw_workload_picker` in `render_lane_cockpit.rs` — the page whose whole argument is the spread across architectures was, until this round, the one race surface fixed to a single workload); and **the equivalence claim is drawn rather than asserted** — the BIT-IDENTICAL OUTPUT card's literal `=` glyph became three strokes of one loss curve, widest first, each colour nested inside the last, captioned to say that you cannot see three lines because there is only one function of the step.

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
component layer       ██████████  NINE modules as of 2026-08-24. The original four —
                                  buttons, badges, the speed selector, letter-spacing —
                                  cover the shapes the mock NAMES. The five added in the
                                  vocabulary-unification pass cover the shapes two pages
                                  both wanted and each had reimplemented: ease_hover,
                                  draw_operation_row, layout_prose, draw_transport,
                                  equalise_row_heights. See its own section below
app shell + rail      ██████████  done, and re-measured against the mock's own CSS
                                  (2026-08-24): eased width curve, a separate label-
                                  fade curve, clipped labels, corrected geometry
keyboard              ██████████  done 2026-08-25: Space/R/[/]/1-6/Escape, one pass at
                                  the top of run_app_shell's draw, every key consumed
ignition              ██████████  done
the headline lane     ██████████  done: three arm columns, three charts, and — since
                                  the 2026-08-25 features round — its own workload
                                  picker over all four architectures (it was fixed to
                                  attention before this), click/drag-to-seek on the
                                  cumulative chart, a Jump-to-crossover button offered
                                  only where a crossover exists, and the equivalence
                                  claim drawn as three nested loss-curve strokes
                                  rather than an "=" glyph
the two guessed lanes ██████████  done 2026-08-24: two-column races against ONE stock
                                  arm each, a workload picker over all four
                                  architectures, a gap chart that settles flat on the
                                  fee (right) or climbs without limit (wrong), hover
                                  readouts, and copy that forks on what the data does
the research page     ██████████  done, and rebuilt 2026-08-24 against the owner's
                                  feedback ledger: it is the LAUNCH page now, its fusion
                                  diagrams genuinely animate, its duplicated spread
                                  section is gone, its wins/loses lists are animated
                                  badges carrying derived figures, and both of its
                                  recorded edge-inset failures are fixed
step-time noise       ██████████  done, every line wobbles inside its measured band
the evidence matrix   ██████████  done 2026-08-24: the real classification matrix from
                                  its own dated snapshot. Category counts against the
                                  closed campaign's 3-per-category bar, provisional cells hatched and excluded,
                                  the fusion-worth spread across both instruments, the
                                  two flippers drawn as a seam, and the batch-axis null
the experiment        ██████████  done 2026-08-24: architecture chooser, shape steppers
designer                          with measured-value chips, the MEASURED/ESTIMATE
                                  contract on every figure, and the lane's own charts
                                  over a synthetic architecture. Headless via --design
```

**343 tests pass, re-measured against the 1.0.0 freeze** — `cargo test -p blaze-gui --release` at `42c3218`, 343 passed, 0 failed, 0 ignored, exit 0, run fresh on 2026-08-25 rather than quoted. That confirms the figure the sentinel fix-forward commit `8a63359` reported (the +2 there are the seek pin and the all-architectures layout-law sweep) and supersedes the **341** this file also carried, re-measured earlier the same day against `cc5d22f`, which predated those two tests. Since the crate is frozen, this is the count a reader should expect to keep seeing; the provenance of the climb follows. 341 was itself the figure the vocabulary-unification pass (`4a9fe23`, then `7fb6407`) and the features round (`5c08dc8`, then the `0.3.0` close `2b00794`) each reported, so the count genuinely held flat through the whole features round and moved only at the sentinel fix-forward. Provenance for the climb that got here: 289 at `710d510`/`da6403a`, 309 at `d415797`, 334 at `4a9fe23` (+25 across the three new components), 341 at `7fb6407` (+7, `equalise_row_heights`'s own tests plus one re-pinned). The figure below narrates the earlier 187-era history, which predates all of that. The count reached 187 at the component layer landing (2026-08-24), up from 164 before it, and **was re-measured at 187 after the typeface swap** — `cargo test -p blaze-gui`, 187 passed, 0 failed, exit 0, run fresh against `d3b9eec`: the swap changed metrics rather than assertions, and no test was relaxed to absorb it. The jump from 164 was 20 new tests across the four component modules, plus a handful from concurrent work on the layout inspector and the screenshot instrument that landed the same day. It includes six tests that drive synthetic pointer presses through the real widget tree to prove a rail click changes the page and a transport click reaches the lane, and a PNG-capture path (`capture_page_as_png`) with its own tests. `cargo build` at the workspace root succeeds with this crate in it. **This count was a snapshot rather than an invariant** — it moved several times in a single day. The 1.0.0 freeze is what turns it into a stable figure rather than a moving one, and the standing instruction is unchanged either way: a figure here that disagrees with reality should be re-measured with `cargo test -p blaze-gui --release` rather than trusted.

---

## The map

```
blaze-gui/
├─ Cargo.toml
├─ CLAUDE.md                       this file
├─ assets/
│  ├─ measured_rates.json          THE SOURCE OF EVERY RATE. Four architectures, each
│  │                               with stock rates, the planner's timeline, its
│  │                               decision, and a provenance stamp. Embedded with
│  │                               include_str!, so the binary is cwd-independent
│  ├─ classification_matrix.json   THE SOURCE OF EVERY VERDICT, and a DATED SNAPSHOT
│  │                               rather than a live view: 45 rows transcribed from
│  │                               crates/blaze-bench/CLAUDE.md's classification table
│  │                               and width sweep at bench-file commit 7eb46ea (the
│  │                               campaign's closure). Two instruments, six groups,
│  │                               per-row band, SNR,
│  │                               provisional and cited flags, plus the two flippers.
│  │                               Read only by the evidence matrix page. Its own
│  │                               provenance contract has a section below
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
└─ src/                            RESTRUCTURED 2026-08-24 from 37 flat files into
   │                               seven folders. The organising rule: anything two
   │                               pages both want lives in a shared layer neither
   │                               page owns. File names and their glosses below are
   │                               unchanged by the move — only their homes moved.
   ├─ main.rs                      argument parsing and the five entry points:
   │                               window, --headless, --layout-report, --screenshot,
   │                               --flame-preview
   ├─ app/                         run_app_shell, show_ignition_overlay,
   │                               draw_atmosphere_layers — the window, rail,
   │                               routing and launch chrome
   ├─ theme/                       design_tokens — colours, type roles, fonts,
   │                               verified glyphs. Still the only place a colour
   │                               is defined
   ├─ components/                  the local component library, page-blind by
   │                               contract: draw_badge, draw_button,
   │                               draw_speed_selector, draw_letter_spaced_label,
   │                               place_row_with_left_and_right,
   │                               draw_fusion_concept_panels
   ├─ charts/                      draw_chart_primitives, draw_cumulative_race_chart,
   │                               draw_step_latency_chart,
   │                               draw_advantage_over_best_stock_chart,
   │                               draw_diverging_bars
   ├─ flame/                       the frozen corpus engine: sample_flame_noise,
   │                               load_flame_corpus, build_flame_eigenbasis,
   │                               draw_organic_ascii_flame
   ├─ model/                       pure arithmetic, no egui anywhere:
   │                               simulate_race_from_measured_rates,
   │                               load_measured_rates, load_classification_matrix,
   │                               model_designer_shape, sample_step_time_noise,
   │                               derive_guessed_lane_setup, format_measurements
   ├─ pages/                       the seven compositions: render_research_page,
   │                               render_lane_cockpit, render_guessed_right_page,
   │                               render_guessed_wrong_page, render_two_arm_race_lane,
   │                               render_evidence_matrix_page,
   │                               render_experiment_designer_page. `render_stub_page.rs`
   │                               is GONE — every page it once stood in for is built,
   │                               and the module was deleted rather than left dead
   └─ instruments/                 capture_page_as_png, inspect_layout_geometry,
                                   run_headless_pilot — the agent-facing verification
                                   surface

   Per-file glosses below predate the move and keep their detail; read a bare
   file name as living in the folder the tree above assigns it.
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
   ├─ draw_scroll_edge_fades.rs      soft gradient edges for EVERY scroll container -
   │                               a fade appears only on an edge with content beyond
   │                               it, so its absence is information too. Applied at
   │                               all five scroll sites by rule
   ├─ fade_content_on_change.rs      the app-wide no-snap rule: any region keyed on
   │                               state gets an eased fade-in when the key changes.
   │                               Wired at page navigation, workload switches and
   │                               designer shape changes; one 0.24s tempo everywhere
   ├─ place_row_with_left_and_right.rs
   │                               one layout helper: a bounded row with content
   │                               pinned to each edge. Exists because egui's own
   │                               right-alignment did not do what it looks like
   ├─ ease_hover.rs                THE ONE HOVER CURVE. `hover_t(ui, id, hovered)` wraps
   │                               `animate_bool_with_time` in the theme's `ease()` on
   │                               `RAIL_EASING`, because egui interpolates LINEARLY and
   │                               duration was never the interesting half. Every hover
   │                               in the app routes through it; before it there were
   │                               three behaviours (instant / linear / absent) and four
   │                               durations claiming to be one
   ├─ draw_operation_row.rs        THE ONE OP-BLOCK DIALECT. The nine-square fusion-plan
   │                               picture, owning the outside-only corner rule (a
   │                               welded run is ONE rounded shape with square seams,
   │                               which is the only thing the diagram says), the
   │                               cold-to-hot fill interpolation, and block fitting.
   │                               Callers keep their own gaps — that is where the
   │                               animation lives — and their own decorations. Extracted
   │                               from the hero panels, which were the faithful version;
   │                               two page copies had each dropped all three
   ├─ layout_prose.rs              column / paragraph / wrapped / draw_section_kicker,
   │                               previously byte-identical in up to four page files.
   │                               Owns the `ui.scope`-inherits-its-layout trap, asserted
   │                               rather than described
   ├─ draw_transport.rs            THE ONE TRANSPORT. play/pause, speed, restart, plus
   │                               `SPEEDS` (1x/5x/12x/25x) and a font-measured
   │                               `transport_height`. Three hand-rolled copies disagreed
   │                               about whether the app has three speeds or four.
   │                               Restart is RETURNED, not a callback: every caller's
   │                               `playing`/`speed` are fields of the struct a closure
   │                               would have to borrow
   ├─ equalise_row_heights.rs      row-mates share height, MEASURED. Replaces three
   │                               `set_min_height` literals (88 / 112 / 96), each a
   │                               claim about a typeface and a window width. One frame
   │                               late by construction and documented as such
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
   ├─ render_lane_cockpit.rs       the headline lane. Owns the three arm columns, the
   │                               per-operation plan strip and its animation, and
   │                               `apportion_chart_heights`, the pure function deciding
   │                               which charts fit the card and which are dropped
   ├─ render_research_page.rs      the landing page, and the page the app LAUNCHES on.
   │                               Returns the page a call to action asked for; the shell
   │                               owns routing. Two-column blocks stack below 980pt of
   │                               content width. Its verdict columns ("Blaze wins when"
   │                               / "loses when") are animated badges whose every figure
   │                               is derived through `RaceModel`, never written
   ├─ derive_guessed_lane_setup.rs which architecture and which stock arm each of the two
   │                               guessed-a-setting lanes opens on, and what its outcome
   │                               is. Pure arithmetic over the rates; no egui. Nothing in
   │                               it names an architecture
   ├─ format_measurements.rs       ONE PRECISION POLICY per kind of measurement, replacing
   │                               four formatters that had each independently decided
   │                               they were the standard: `signed_percent` (magnitude-
   │                               scaled — 0 decimals above 100, 1 above 10, 2 above 0.01,
   │                               3 below, trailing zeros stripped, so the same function
   │                               prints both `+1411%` and `-4.22%` correctly), `seconds`,
   │                               `signed_seconds`, `clock_seconds` (fixed-width, because a
   │                               magnitude-scaled running clock would reflow its own
   │                               digits under the eye every power of ten), and
   │                               `milliseconds_per_step` (two decimals, not one — one
   │                               decimal rounds attention's whole 0.84 ms/step headline
   │                               result into invisibility). No egui; pure string
   │                               formatting over `f64`, total on NaN and both infinities
   ├─ render_two_arm_race_lane.rs  the two-column race BOTH guessed lanes are drawn from:
   │                               arm columns, the cumulative and gap charts, the hover
   │                               readout, the explanation column and the transport. One
   │                               module for both, so the pair cannot drift apart
   ├─ render_guessed_right_page.rs the anti-hype lane's identity and its own acceptance
   │                               tests: the gap settles onto exactly the fee
   ├─ render_guessed_wrong_page.rs the runaway lane's identity and its own acceptance
   │                               tests: the gap only ever grows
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
   ├─ draw_chart_primitives.rs     axes, ticks, dashed lines, range mapping, and the
   │                               hover readout every chart shows under the pointer.
   │                               Its figures are always the exact model, never a drawn
   │                               point
   ├─ load_classification_matrix.rs
   │                               serde types over assets/classification_matrix.json, plus
   │                               every derivation the matrix page draws: the category
   │                               counts, the spread's row set and its two extremes, the
   │                               per-category card lists, the unresolved rows and the
   │                               batch-axis sweep. The counting rule lives here, in one
   │                               function, because it is the page's whole honesty claim
   ├─ render_evidence_matrix_page.rs
   │                               the evidence matrix: provenance strip, the three category
   │                               cards against the closed 3-per-category bar, the fusion-worth spread,
   │                               one card per measured cell with provisional cells hatched,
   │                               the two category flippers drawn as a seam, the batch-axis
   │                               null, and the shapes that resolved nothing
   ├─ model_designer_shape.rs      the designer's model, and the only place in the crate that
   │                               COMPUTES a rate rather than reading one. Turns a chosen
   │                               shape into the four rates RaceModel consumes, and decides
   │                               what may be estimated from what. Pure arithmetic, no egui
   ├─ render_experiment_designer_page.rs
   │                               the experiment designer: architecture chooser, shape
   │                               steppers with measured-value chips, transport, the
   │                               MEASURED/ESTIMATE contract, three arm readouts and the
   │                               lane's own two charts over a synthetic architecture
   ├─ draw_cumulative_race_chart.rs
   │                               solid lines are the run as drawn, dashed are the exact model.
   │                               `as_run_polylines` builds all three arms together, because
   │                               each line's presentational jitter is sized against its
   │                               distance to the others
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
    --arch attention | mlp1025 | chain | cnn — switch every race surface to
    that architecture first. Added 2026-08-25 after a sentinel measured that
    the workload picker had made each race page four views while the laws
    only ever saw the default one; a dedicated test now sweeps all of them.

cargo run -p blaze-gui -- --screenshot lane --out /path/to/lane.png --size 1440x920 --frame 30 --rail-open
    --arch works here identically.
    Render one page offscreen to a real PNG. No window, no surface, no display
    handle anywhere in the call path — see the no-window contract below.
    Pages: research | lane | guessed-right | guessed-wrong | matrix |
    designer | ignition (the launch overlay itself, mid-fade).
    --size defaults to 1440x920. --frame defaults to 30 (half a second of
    simulated time) and must stay there or higher for a page carrying an
    `egui::Area` — see capture_page_as_png's own module doc and the trap
    below for why. --scroll <points> delivers a real wheel event over the
    page centre on frame 1, defaulting to 0.0 — the same path a trackpad
    takes, so egui's smooth-scrolling and any scroll-state-dependent effect
    (the scroll-edge fade's eased strength) see exactly what they see live.
    Built 2026-08-24 (`1cdcaa7`) because a scroll-state defect on a scrolling
    page cannot be reproduced by any unscrolled capture. Exit 2 on an
    unknown page, a bad --scroll value, or a write failure.

cargo run -p blaze-gui -- --design mlp1025 --width 1024
    The experiment designer's model with no window, as one JSON object: the four
    rates, the work scale, the fusion worth, the decision, whether the shape is
    MEASURED or an ESTIMATE, and the sentence saying where the worth came from.
    --design takes an architecture key from measured_rates.json and defaults to
    mlp1025. Every shape parameter of that architecture is settable by its own
    name: --batch, --width, --depth, --seq, --dim, --size, --channels.
    Exit 2 on an unknown architecture, a non-numeric value, or a value outside
    the measured range. This is how the estimate model is checked without
    looking at the page, and it is what proves the alignment flip: --width 1024
    and --width 1025 return opposite decisions.

cargo run -p blaze-gui -- --flame-preview --seconds 3
    Render the ignition flame as text.

cargo test -p blaze-gui
```

### The no-window contract

Permanent for the whole redesign fleet, per the owner's standing instruction: nothing in this crate may open a visible window, steal focus, or appear in the dock, on a machine in active personal use. `--screenshot` is built to that contract rather than around it. `egui_kittest::wgpu::WgpuTestRenderer` builds its `wgpu::Device` through `WgpuSetupCreateNew::without_display_handle()` — no surface is ever requested, and adapter selection is sorted to prefer a software rasteriser over any GPU (read directly from `egui_kittest-0.36.1/src/wgpu.rs` at the pinned version, not assumed from its name). Nothing in `capture_page_as_png.rs`, or in anything it calls, constructs a winit event loop or invokes `eframe::run_native` — the only place in this crate that does either is `main.rs`'s window entry point, which `--screenshot` never reaches. **The evidence for that is structural, and the test named after it proves less than its name suggests.** `capture_page_as_png::tests::capturing_a_page_opens_no_window` calls `capture` and asserts the returned image's dimensions: it proves the offscreen path runs and produces pixels, not that a window is unreachable. An independent review found the module doc claiming it asserted the absence of any `winit` symbol from the call graph, which it never did; that claim is now corrected at the source. What actually holds the guarantee is the dependency shape (`egui_kittest` built without its `eframe` feature, so `setup_eframe` is not compiled in), the surface-free device creation above, and the fact that `eframe::run_native` is reachable from exactly one place in the crate.

That one place is why this section gained a second guard. **`--screenshot` used to be selected by whether its *value parsed*, not by whether the flag was *present*** — uniquely among this binary's modes. A trailing `--screenshot`, or a fleet script whose page variable expanded to nothing, produced `None`, fell past every remaining branch, and reached `run_native`, opening a window on a machine in active personal use. `--layout-report` and `--headless` were always presence-triggered and were never exposed to it. Presence now decides all three, and `every_windowless_mode_is_chosen_by_a_flags_presence_not_by_its_value_parsing` pins the argument shape. Every malformed invocation exits 2: missing page value, unknown page, bad `--size`, bad `--frame`.

---

## The component layer — the contract for page agents

**Pages compose these. A page does not hand-draw a rounded rectangle, a bare `ui.button`, or a manually-spaced string.** That is the whole rule this section exists to state: every visual primitive the mock's CSS names as a reusable class (`.btn`, `.badge`, `.speed`, and anything using `letter-spacing`) now has exactly one Rust function that draws it, and a page redesign reaches for that function rather than reimplementing the mock's CSS by hand a second time. `design_tokens.rs` remains the rule for colour; this layer is the equivalent rule for these shapes.

**The rule extended past CSS classes on 2026-08-24, and the extension is the more useful half.** Three isolated reviews of this crate converged on the same finding: the four original components covered the shapes the mock happens to *name*, and every shape it does not name had been reimplemented per page — the op-block diagram three ways, the prose column four times, the transport three times, a hover curve five times at four durations. Those were not style drift; each copy had dropped something load-bearing, and none of it was visible in any single screenshot because no two copies are ever on screen together. So the layer now covers **any shape two pages both want**, whether or not the mock gives it a class name, and the test for whether something belongs here is duplication rather than CSS. Five modules landed under that rule: `ease_hover`, `draw_operation_row`, `layout_prose`, `draw_transport`, `equalise_row_heights`.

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

**"No single rule survives all four" was removed rather than differentiated.** It drew the same four architectures the headline bars draw, in the same shape, immediately below them, and the owner named it as duplicated material. What went with it is `fusion_worth_rows` and `BarScale::SignedLogarithmic`'s only call site on this page.

**One figure did leave with it, and the first account of this change wrongly said none did.** The claim was that the four result cards carry every figure the bars plotted. That holds for three of the four: the cards lead with `headline_pct`, which equals `fusion_worth_pct` everywhere except attention, where the rule is worth about +4% and the card shows -4.2%, the distance below the framework's pick at which the intermediate plan sits. So attention's fusion-worth figure now appears nowhere on this page. The removal is still what the ledger asked for; the honest description of it is that the page traded one number for the absence of a duplicated chart.

That absence also broke the cards' caption, which claimed to describe "what the fuse-everything rule is worth" and had been true only because the bars beneath it carried the figure it named. It is now derived by `result_cards_caption`, which names whichever architectures disagree between the two fields rather than hard-coding today's one, so it stays true as the 4/4/4 sweep adds rows. **The transferable shape: deleting a section can falsify a caption belonging to a different section, because the two were jointly true. A dedupe's blast radius includes whatever was leaning on the thing removed.**

**Every figure in the verdict columns is derived, and the previous copy is why that matters.** It asserted the A/B costs "2x to 12x Blaze's fee" and that the crossover is "seconds to minutes on everything measured". Neither was computed; both were transcribed from the mockup. The second was also **false**: three of the four architectures have no crossover at all against a correct guess, so a figure summarising "everything measured" was quoting architectures with no such number. Both now come out of `RaceModel`, and `no_figure_in_the_verdict_columns_is_written_rather_than_measured` proves it by editing the data and asserting the strings move.

**The verdict badges breathe, and the reason is a defect worth keeping written down.** The first version of that animation was a staggered reveal: each entry rising in shortly after the one above it. It was correct, tested, and had never once been seen. `time` on this page is the app's absolute clock rather than a per-page one, so the reveal ran in the first half second of the process, and the ignition overlay covers the whole window for 3.4 seconds. The curtain lifted on a finished animation every time. The entries now also breathe on a slow phase-staggered opacity cycle, which is visible whenever the page is, and `the_badges_keep_moving_after_the_ignition_overlay_has_cleared` samples only after 3.4s so the same mistake cannot come back. **The general form: an animation keyed to app-absolute time plays once, at launch, behind the ignition. Anything meant to be seen has to still be moving after the curtain lifts.**

**Hover is real everywhere the mock has it.** Result cards warm their border through `card_warm` and lift 2pt, height-neutrally, so nothing below them moves as a pointer travels along the row. A hovered bar swaps its annotation for the exact seconds behind the percentage, in place, rather than raising a tooltip that would cover the neighbouring bars the hovered one is being compared against.

---

## The two guessed-a-setting lanes

A user of stock Burn has one switch with two positions, `fusion = full | none`, and no way to know which position is right for the architecture in front of them. These two pages are that switch shown in both positions, against Blaze.

**They open on the same workload on purpose.** `derive_guessed_lane_setup::default_architecture_key` ranks the bundled architectures by `switch_leverage` - the ratio of the slower stock rate to the faster one - and both lanes take the winner, so the pair reads as two positions of one switch rather than as two unrelated races. On today's data that is the elementwise chain at 14.4x. Nothing names an architecture; adding a fifth to the data file re-decides both defaults on its own. The right-hand lane applies one extra filter first, described below.

| | guessed-right | guessed-wrong |
|---|---|---|
| stock arm raced | the faster setting | the slower one |
| what Blaze does | matches its rate, or beats it | beats it, always |
| the gap chart | dives to the fee, then flat | climbs, and keeps climbing |
| crossover marker | drawn when there genuinely is one | never drawn, and that is correct |
| headline figure | the selection fee, in seconds | ms wasted per step |

**The right-hand lane's copy forks, and the fork is derived.** `guessed_right_outcome` returns `FeeForever` when the settled rate merely matches the correct setting - the case on the chain, the CNN and the residual MLP - and `Repaid { crossover_step }` when Blaze beats even the correct setting, which is attention, where the plan it finds is one the switch cannot express at either position. The page says "the entire cost of measuring, paid once" in the first case and "repaid by step 673" in the second. `the_right_hand_lanes_headline_figure_matches_the_architectures_own_outcome` pins that per architecture, so the page cannot claim a repayment that never happens.

The default deliberately prefers a `FeeForever` workload. An architecture where Blaze overtakes the lucky guess flatters Blaze and thereby defeats the lane, whose whole job is to be the honest column that makes the other two believable. Attention is one picker click away for anyone who wants it.

**The wrong-hand lane draws no crossover marker, and that is a decision rather than an omission.** Blaze warms up on the framework's own plan, which is never slower than the wrong setting, so it leads from the first step and there is nothing to cross. `RaceModel::crossover_step_vs` reports the settle step there off a negative fee, and drawing it would put a diamond on a moment where nothing happened. The forward element on that lane is the projection instead, captioned with the gap at the horizon, because "widens without limit" is an adverb until it is a number at a stated step.

### What is derived, and from what

Every figure on both pages comes through `RaceModel` from `assets/measured_rates.json`. Nothing is written into the UI. The load-bearing ones:

```
the fee            selection_fee_seconds_vs(the lane's own arm)
the gap            cumulative_seconds(arm) - cumulative_seconds(Blaze), at the step
the per-step gain  rate_ms(arm) - rate_ms(Blaze), floored at zero
the crossover      crossover_step_vs(the lane's own arm), and only when the fee is positive
the A/B figure     cumulative_seconds(StockFull) + cumulative_seconds(StockNone) at 1200 steps
```

The 1200 steps in that last row match the project's own branch 2 table, which is reported at N=1200, so the A/B figure and the across-workloads block are comparable with the record rather than with a run length chosen for this page.

**Every settled claim is phase-gated.** The footer and the gap-chart caption both assert a settled state, and both used to assert it from step zero - so for roughly nineteen seconds of wall clock after each restart at 1x, the honesty lane's footer read "this gap has stopped moving" while the drawn gap was visibly still opening. They now check `planner_phase` and say "still measuring, behind by X s so far, of an expected Y" until the planner commits.

The fee the right-hand lane leads with on its default workload is **0.3888 s**, which is the root record's chain fee of 0.38 s reproduced through the simulator rather than restated.

### Checking them without a screen

```
cargo run -p blaze-gui -- --headless --lane guessed-right --steps 1200 | tail -1
cargo run -p blaze-gui -- --headless --lane guessed-wrong  --steps 1200 | tail -1
cargo run -p blaze-gui -- --headless --lane guessed-right --arch attention --steps 1200 | tail -1
```

The verdict object carries a `lane_view` block: the reference arm, the gap at the end and at half the run, the per-step gain, the fee against that arm, and the repayment step or null. **`--lane` now changes the verdict, not only the architecture.** It used to select an architecture and nothing else, so the verdict reported the gap against the *best* stock arm on both pages - the right reference on one of them and silently the wrong one on the other. The three commands above are the two lanes' two shapes plus the repaid branch: a gap flat at -0.3888 s at both horizons, a gap that doubles from 24.79 to 49.96 s, and a repayment at step 673.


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

### `assets/classification_matrix.json` is a dated snapshot, and that is a contract rather than a caveat

The second data file, added 2026-08-24 with the evidence matrix page. It answers a different question from `measured_rates.json` (what category is this architecture in, rather than how fast does it run) and it is stamped at a different commit, which is why it is a separate file rather than more fields on the first.

**It is a transcription of `crates/blaze-bench/CLAUDE.md`'s classification table and width sweep, taken at that file's commit `7eb46ea`, the campaign's closure commit.** The campaign behind the table is closed by owner decision at three-plus per category, so the snapshot is stable rather than racing a live sweep. The snapshot therefore carries `provenance.kind = "dated snapshot"`, `snapshot_commit`, `repo_head_at_snapshot` and a `staleness_note`, and the page prints all four in its provenance strip. **Refreshing it means re-transcribing from the bench file and re-stamping the commit**, and the tests that pin the counts and the spread's two extremes are what tell you the refresh changed something.

Four rules govern what the data may claim, and each one exists because the alternative would overstate the result:

| Rule | Why |
|---|---|
| `instrument` is `classification` or `width_sweep`, and the two are never mixed into a count | A classification row pays a full plan search and takes a verdict. A width-sweep row is a forced-plan screen with no enumeration and no selection, so it answers only what fusion is worth. The bench file states plainly that a number taken under one protocol cannot be compared with one taken under the other |
| Category counts are distinct `(architecture, verdict)` pairs over classification rows, excluding `provisional` and `unclassifiable` | Counting cells rather than architectures would put the chain's four batch rows into the full-fusion total and read as a far more complete sweep than the one that ran |
| An architecture that flips category is counted in **both** | The residual MLP genuinely is a full-fusion workload at width 1024 and a no-fusion workload at width 1025. That is the finding, not a double count |
| `group = "batch_axis"` rows are off the spread and off the category cards | They are a swept null about one axis rather than a classification. Their largest cell reads +3733% and would dominate any scale it shared. They have their own section on the page |

`short_label` exists because the spread chart's label column is a fixed width and a clipped label hid exactly the distinction the page exists to draw: the first capture rendered `attention dim 256` and `attention dim 257` as the same visible string. A test pins every spread label to fifteen characters and to uniqueness.

**The derived figures the snapshot currently produces are 8 full fusion, 2 intermediate and 2 no fusion against a target of 5 each**, with two provisional intermediates and one architecture unresolved. That imbalance is the recorded story rather than a defect: the intermediate category is the one the sweep was launched to fill and it is still the emptiest.

### The designer is the only place in the crate that computes a rate

Everywhere else, a number is read from a file. `model_designer_shape.rs` derives one, which is a different kind of claim, so the whole module is built around saying so.

It produces the four rates `RaceModel` consumes, from four derivations: a work scale (an arithmetic cost proxy against the architecture's measured base shape), the fusion worth at the chosen shape, the selection fee (carried across as the base's own sampling premium over its settled rate, so it scales with step cost on its own), and the intermediate advantage, which applies only where an intermediate plan was actually measured to win.

**At the base shape it replays rather than models.** `design()` returns the bundled architecture untouched when every parameter is at its measured value. That is not an optimisation: running the base shape through the derivation produced numbers *close* to the measurements and not equal to them, because the fusion-worth figure the sweep recorded for a shape and the figure the branch-2 rates were taken under are two different measurements. A test caught it, and the fix is what makes the `MEASURED` badge a claim rather than a decoration. A reader can verify it by moving a parameter and moving it back.

Three refusals are load-bearing, and each cites the bench folder rather than inventing a mechanism:

- **The residual MLP is interpolated within its alignment class and never across it.** The governing variable is divisibility of the matmul inner dimension by the vector width, on four rows in both directions. Averaging 1024 and 1025 would manufacture a value at a width the mechanism says cannot exist.
- **That mechanism is not applied to attention.** The bench file says alignment explains the MLP and does not explain attention: dim 384 is divisible by 128 and still refuses fusion. Attention interpolates over its own measured dims and claims no rule. Because dim is a whole number and the measured points either side of the flip are 256 and 257, no interpolated value is ever produced across the discontinuity.
- **Nothing is estimated outside the measured range.** Every parameter's range is what was swept, and neither the chooser nor `--design` can leave it.

An architecture with no swept axis (the CNN) holds its fusion worth at the base value and says so in words, rather than inventing an axis it was never measured on.

**Trap: `--design`'s per-parameter flags include `--width`, which `--layout-report` also uses.** The two never collide, because `--layout-report` is a presence-triggered branch checked earlier and returns before `--design` is reached. Anything added between them needs to keep that ordering.

---

## Invariants

- **Blaze's settled rate can never be worse than the best stock rate.** The framework's own plan is always one of the candidates it measures. Enforced by a test over the data file.
- **Loss and accuracy are functions of the step alone**, so they are bit-identical across all three arms. That identity is the claim the whole project rests on: fusion changes how long a step takes, never what it computes. The headless verdict re-checks it on every run and reports `loss_identical_across_arms`.
- **The wobble is display only, and the split now runs through the charts rather than around them.** This invariant used to read "clocks, charts, crossovers and verdicts all use the exact model", and half of it stopped being true when the lines became walks. What holds now: clocks, crossovers, selection fees, the forecast half of every line and every headless verdict field use the exact model, and the drawn portion of a line uses the exact model plus a bounded wobble. Anything a viewer could read as a number is exact; only the shape of a line is decorated.

  **Three layers, not two, since 2026-08-24.** The lane's cumulative chart adds a presentational displacement on top of the honest wobble, because the honest one is invisible at that scale and the owner asked for jagged rising lines. It lives in `draw_cumulative_race_chart` and never in `RaceModel`, which is what keeps `--headless` byte-identical - verified by running all twelve lane and architecture combinations with and without the change. Its safety is structural rather than a tolerance: the large half of the displacement is **identical across all three arms at a given step**, so it cancels out of every pairwise difference and no crossing can move at any amplitude, and the small half that does differ per arm is bounded by a fraction of the distance to the nearest other line. The **hover readouts are part of this invariant and are the widget most able to break it**: every figure they print comes from `cumulative_seconds` / `step_ms` / `advantage_seconds`, never from a drawn point.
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
- **A screenshot cannot tell you a glyph is missing, and the glyph guard can.** Building the designer's shape stepper, its minus control was written as `\u{2212}` MINUS SIGN, which is the typographically correct character next to a plus. None of the five bundled faces carries it. The capture of the page looked entirely correct: at 12.5pt the fallback rendered as something close enough to a dash that it read as one, in three separate reviews of three separate screenshots. What caught it was `inspect_layout_geometry::tests::no_page_draws_a_character_the_copy_rules_ban_or_the_fonts_lack`, mechanically, on a character nobody had thought to check. The fix is an ASCII hyphen. The general property: **the screenshot instrument answers whether a page is beautiful and cannot answer whether a glyph exists**, so a new character in copy is a question for the guard rather than for the eye, and the two instruments are not substitutes.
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

  **What this proved, the moment it ran on the real app rather than on synthetic tests:** the lane's third arm column sits at 0pt from the right window edge at every one of the four size/rail combinations this crate supports — the exact defect reported, reproduced and pinned as a regression test (`the_lane_reports_exactly_the_known_right_edge_defect_and_nothing_else_new`). It also found a second, independent instance of the same class on the research page, **which this entry used to attribute to the "no single rule survives all four" bar-magnitude grid and which turned out to be the four result cards above it**. The Gaps section below owns that one's measured figures, its real cause and its fix (landed 2026-08-24); it is no longer an open finding. **The lane's own finding is fixed too, in `0e745ed`, and neither is open any more** — this paragraph is kept for what the law proved on first contact with the real app, not as a live defect list. What the lane's fix established is worth carrying up here, because the law's report pointed at the wrong cause: 0pt of clearance looked like a missing right inset, and the lane's content area had a 28pt one all along. The columns were escaping it through `item_spacing` inserted around their own gaps and through frame strokes no width reserve had counted. A law that localises a defect to a rectangle still leaves the mechanism to be measured.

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
- **`Ui::scope_builder` charges its content's height to the parent a second time, and `Ui::new_child` does not.** The two look interchangeable and differ in exactly one line: `scope_builder` calls `advance_cursor_after_rect(child.min_rect())` on the way out. Drawing into a rectangle that has *already* been allocated with `allocate_exact_size` therefore advances the parent cursor twice. Measured on the guessed lanes at 1080x720: a 490pt body allocated once, drawn as two `scope_builder` columns, left the parent cursor at y=759 in a 720pt window, and the transport row below it was pushed off the bottom. `new_child` builds the same child `Ui` and leaves the cursor alone, which is what a fixed two-column body actually wants. `place_row_with_left_and_right::place_row` uses the `scope_builder` form on the same allocate-then-draw shape; it has not bitten there because its content is a single short row, but the mechanism is identical and it is the first place to look if a row ever grows unexpectedly.
- **A non-scrolling page that overflows reports NO layout problem, because egui culls the overflow before it is painted.** This file already records the mirror of this for scrolling pages checked at window height; the same mechanism hides the opposite failure. Both guessed lanes at 1080x720 with the rail open had their entire transport row below the fold - no Pause, no Restart, no speed selector - while the edge-inset, gutter, overlap and off-screen laws all reported clean, because a widget that is never painted emits no shape for any of them to see. **A geometry law can only ever be evidence about what was drawn.** The guard is a positive assertion instead: `both_guessed_lanes_keep_their_transport_on_screen_at_the_narrowest_window` requires the transport's own strings to be *present* at the floor size, in both rail states. Any fixed-height page added later needs its own version of that assertion; the laws will not supply one.
- **A card's width is a request, and an over-wide row inside it is granted rather than clipped.** `ui.set_width(inner)` does not stop an `ui.horizontal` whose children total more than `inner` - the card grows instead, and every sibling to its right moves. On the guessed lanes this put the explanation card 8pt from the right window edge at 1080x720 rail-open, which the edge-inset law did catch, and the cause was two rows inside a column card: a clock beside a rate, and a title beside a badge. `place_row_with_left_and_right::place_row` is the fix, because it bounds both halves against a width the caller already knows. Two further guards came with it, both derived rather than tuned: the clock's font shrinks to whatever fits when the number reaches three digits of seconds, and the badge beside a column title is dropped entirely when keeping it would truncate the title, since which arm a column is is the one thing that column cannot afford to lose.
- **`snapshot`'s `scrolls` flag decides whether the bottom-edge law runs at all, so a page misclassified there is not checked wrongly, it is not checked.** The flag is derived from a page-name match, and a fixed-height page left out of that match is treated as a scrolling document - where content ending above the fold is the page working, so the bottom-edge check is skipped by design. The two guessed lanes were missing from it while being exactly the pages pinned to a vertical budget and therefore the most likely to run past the bottom. It reported them clean throughout; the check simply never ran. Corrected in `snapshot` **and** in the tests' own `sizes_for`, which are two separate lists that have to agree, and any new fixed-height page has to be added to both.

  **Superseded, `1cdcaa7`, 2026-08-24: the guessed lanes stopped being fixed-height pages at all.** `render_two_arm_race_lane` was the only page in the app that could not scroll — it fitted a short window by height-gating three explanation blocks, one of them among the strongest in the app, and let the rest clip silently at the window edge. It now scrolls between the workload picker and a transport that stays pinned *outside* the scroll area, with a 620pt floor on the body height (the measured height at which every explanation block fits with nothing dropped). The `scrolls` classification for both guessed lanes flipped in the same change, in both of the two lists this trap says must agree — `snapshot`'s own flag and the tests' `sizes_for` — so the fixed-page bottom-edge law this bullet describes no longer runs for either lane; their transport's own presence assertion (the bullet above) carries that duty instead, which it already did. The trap's mechanism — a page misclassified in `scrolls` is not checked wrongly, it is not checked — remains true and general; only the guessed lanes' own classification moved.
- **A hover-only readout is invisible to `snapshot`, which feeds no input events at all.** Anything drawn only under a pointer - the guessed lanes' whole chart readout - is absent from every ordinary layout snapshot, so "no problems found" says nothing about it. `snapshot_hovering` re-sends `PointerMoved` on every frame (a single move on frame one is stale by the frame the readout is drawn) and is what makes that path checkable at all.

- **`Color32`'s accessors return PREMULTIPLIED bytes, so rebuilding a colour through `from_rgba_unmultiplied` multiplies by alpha twice.** It is an identity for opaque colours and a silent darkening for every translucent one, which is why four separate helpers in this crate carried it without anything ever failing: the theme's `lerp_colour`, a private copy in `draw_fusion_concept_panels`, and the private fade helpers in `run_app_shell`, `show_ignition_overlay` and `draw_diverging_bars` were each only ever called with opaque input. It surfaced the moment the two-arm lane's leader border needed to ease toward `LEADER_BORDER` (`rgba(246,130,31,.6)`), which is the app's first translucent interpolation. `lerp_colour` and the new `with_opacity` both build with `from_rgba_premultiplied`; the guard is `interpolating_to_a_translucent_colour_returns_that_colour_and_not_a_darker_one`, written against a translucent endpoint on purpose because with two opaque colours the wrong implementation passes every assertion.

- **`Context::animate_bool_with_time` initialises an id it has never seen to its TARGET value rather than animating toward it.** A hover probed on its very first frame legitimately reports `1.0`, and a test that omits a resting frame is therefore measuring egui's initialisation rather than the curve — it reports "no easing" against a perfectly good implementation. Every test in `ease_hover` starts with at least one unhovered frame, and the reason is written at the fixture rather than in a commit nobody will find.

- **A test that restates a constant instead of reading it goes stale silently, and this crate has a worked instance.** `the_landing_page_carries_every_block_the_design_calls_for` snapshotted the landing page at a hardcoded `1800.0` while `SCROLLING_PAGE_HEIGHTS` said `2600.0`. Measured: the page drew 97 strings at 1800pt against 104 at 2600pt, so **seven blocks were already being culled before the assertion ever ran** — the test passed only because the particular strings it names happened to sit above that fold. That is the recorded scrolling-page trap firing inside the very test written to guard against it. A row-height change moved one string further down and the luck ran out. The height is read from the constant now.

- **A row that equalises its members by `set_min_height(shared)` cannot measure itself.** Each member then reports `shared` as its own height, so the next frame's measurement reads back its own previous answer and the row can never shrink when a caption gets shorter. The three rows using `equalise_row_heights` measure the content's natural height first (`ui.min_rect()` before any padding) and then `add_space` up to the shared height — the other order looks identical and ratchets.

- **A gradient fade drawn at the right place is still unreadable if it is too thin and too abrupt.** `draw_scroll_edge_fades`'s original strip was 30pt, linear, at 92% alpha: over ordinary content it read as a hard slice with a one-line shadow, and over the furnace glow at the window bottom it flattened the atmosphere into a detached grey band — reported by the owner as looking wrong, not as missing. Widened to 64pt with a quadratic profile across six vertex rows (dense at the edge, dying off gently), which reads as content dissolving rather than being cut. Fixed and verified `1cdcaa7`, 2026-08-24. **The verification needed a new capability first**: a scroll-state defect cannot be reproduced by an unscrolled capture, which is why `--scroll` (documented above) exists at all — the diagnosis ran entirely offscreen once it did. **A methodological trap surfaced while verifying it, worth carrying past this one fix**: the first pixel probe of that session concluded the top fade was missing entirely, because `sips`'s crop-offset flag silently does not compose with `-c`, and the "top edge" under inspection was actually the image centre. A second probe with a bright reference colour settled it in one frame — the fade had been painting correctly all along, merely too thin to see. A capture tool's own flags are as capable of lying about what you're looking at as the thing being captured.
- **A segment's clickable box is wider than its label, so the gap between two labels is not a gap between two segments.** Re-pinning the lane's synthetic-pointer transport test after the speed selector gained a fourth segment, a coordinate chosen in the visual gap between `12x` and `25x` still landed inside `12x`, because `draw_speed_selector` pads each segment by 13pt either side. Take click coordinates from `--layout-report`'s own printed boxes, which are label boxes, and aim at label centres.

## Findings

- **A physically honest cumulative wobble is invisible.** Cumulative time is a running total, so a walk of 400 steps each varying by attention's measured 0.46% deviates from its own straight line by about 1.6 ms. Measured headless: max drawn-versus-exact deviation 0.0016 s over 400 steps. On a 17-second axis in a 379pt chart that is 0.036pt, which is a thirtieth of a pixel. Per-step latency is where the same variation appears at full amplitude, which is why `draw_step_latency_chart` exists.

  **This finding used to end with a decision - that the cumulative lines should therefore stay straight, because exaggerating the wobble would draw variability the machine never had. That decision was overruled by the owner on 2026-08-24 and is retired**, since leaving it here would make this file contradict what the chart now does. The arithmetic above is unchanged and still correct; what changed is the reading of it. A rising line drawn perfectly straight is not neutral - it claims an identical slope at every point, which is its own false statement about training, and it was the first thing the owner asked to fix. The chart therefore carries a **third, openly presentational layer** on top of the exact model and the honest wobble, described in `draw_cumulative_race_chart`'s module doc and fenced so that being visible cannot make it a claim: a shared component that cancels out of every pairwise difference, a small gap-bounded differential, no effect on the dashed forecast, a fade to zero at the live head, and nothing whatsoever in the model or the headless output. The honest reading of the retirement is that this entry had conflated a measurement with a drawing decision.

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
| The cumulative jitter's large component is **shared by all three arms**, not per-arm | A per-arm displacement bounded by the gap to its neighbours is provably crossing-safe and was measured drawing nothing: on this lane's workload the arms sit within a fifth of a second of each other, about 0.6pt, so the bound clamped the wobble to a quarter of a point exactly where the viewer looks. An identical shift cancels out of every pairwise difference, so it is safe at *any* amplitude by algebra rather than by tolerance, and it reads as the thermal tide three arms on one machine would actually share | egui gaining a way to draw a textured stroke, which would let the line look jagged without moving its own geometry at all |
| The presentational jitter lives in the chart, never in `RaceModel` | `run_headless_pilot` publishes `cumulative_drawn_s` straight from `noisy_cumulative_seconds`, so amplifying it model-side would silently rewrite the headless record. Verified byte-identical across all twelve lane and architecture combinations | Nothing. The headless output is a published artefact |
| At the floor size the lane drops a chart rather than shrinking all three | Three charts need about 167pt and the card has 156pt. Each chart's `draw` returns early below its own minimum, so an even split does not degrade gracefully - it silently draws nothing, which reads as a design with fewer charts. A deliberate drop is legible; starvation is not | The lane gaining vertical room, from a taller minimum window or a shorter column stack |
| The plan strip draws one block per **operation**, not per fused group | The mock's `.plan .pb` rule specifies exactly that, with grouping carried by gap width and corner radius; its lane demo script takes the coarser shortcut and the landing page's fusion panels do not. Per-group rectangles threw away the operation count, which is the thing being partitioned | Nothing. The stylesheet is the design authority and the per-op form is what makes the partition readable |
| The strip's gaps scale down before its blocks do | Nine cut gaps at their nominal 11pt come to 88pt, more than the whole strip once the rail is expanded at 1080pt, and holding them collapsed the blocks to 1pt slivers that ran under the label. A 4pt gap says "the plan cuts here" as clearly as an 11pt one; a 1pt block says nothing | A minimum window wide enough that the nominal gaps always fit |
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

- **`render_stub_page.rs` is gone.** This bullet used to record it as orphaned dead code awaiting a deletion pass; a search of `crates/blaze-gui/src` (2026-08-25, against `cc5d22f`) finds no such file and no `StubPage` reference anywhere in the tree. The deletion this bullet used to ask for has happened; it is kept only as the closed record of the finding, since the file it named no longer exists to re-check.

- **The matrix page's snapshot can still go stale, and nothing warns you automatically.** `assets/classification_matrix.json` is stamped at bench-file commit `7eb46ea`, the closure commit; the campaign is closed, so drift now only arrives if a dormant thread (the moe depth control, the occupancy tails, shared_trunk's first timing) reopens. The page says so in words, which is the honest floor rather than the fix. A real fix would be a check that compares the stamped commit against the bench file's current one and fails when they diverge, and it is not built. Until it is, refreshing the snapshot is a manual re-transcription, and the tests pinning the counts and the spread's extremes are what tell you the refresh moved something.

- **The designer's work-scale proxy is unvalidated against any measurement.** The fusion-worth half of the model is anchored to measured cells and labelled per figure; the work scale is arithmetic (`b·d·w²` and friends) with nothing measured to check it against, because no architecture here was swept on batch and width and depth. So an estimate's *ratio* between arms rests on measured evidence while its *absolute* rate rests on a proxy. The page's ESTIMATE badge covers both, and it does not distinguish them. Distinguishing them would need a shape sweep that has not been run.

- **The typeface gap is CLOSED as of 2026-08-24 — the mock's three families are bundled.** This bullet used to record it as the fleet's most valuable open decision; it was taken, before the page fleet ran, on the argument that it is one table today and four broken pages later. What remains open is one role, `body_strong`, described below.

  `assets/fonts/` carries five faces, all **SIL Open Font License 1.1**: `SpaceGrotesk-Bold.ttf` and `SpaceGrotesk-Medium.ttf` (Space Grotesk v2.0.0), `InterVariable.ttf` (Inter v4.1), and `JetBrainsMonoNL-Regular.ttf` / `-Bold.ttf` (JetBrains Mono, the **NL / no-ligatures** cut). They are `include_bytes!`-embedded so the binary stays cwd-independent, exactly as `measured_rates.json` is, and they cost about 5.7 MB.

  **The NL cut is deliberate.** This is the font every number, log line and axis label is drawn in, and standard JetBrains Mono substitutes ligatures for pairs like `->` and `!=` — which merges two characters into one glyph and changes what the layout instrument measures. Numerals are identical either way, so the ligature-free cut costs nothing this app wanted and removes a class of measurement surprise.

  **Acquisition, recorded so nobody re-fights it.** Google's `css2` endpoint returns TTF only when **no** User-Agent header is sent — a desktop UA gets woff2, which `ab_glyph` cannot read — and it begins serving a bot interstitial after a few requests. The upstream GitHub raw URLs were blocked outright. What worked was the **jsdelivr mirror of the official repositories** for Space Grotesk and Inter, and a copy out of the machine's own `~/Library/Fonts` for JetBrains Mono. The faces are copied into the crate rather than referenced from a user font directory, so a clone builds on any machine.

- **`body_strong` renders at Regular, and it is the one role the bundle cannot serve.** Inter ships here as a variable font, and `ab_glyph` instantiates a variable font at its **default instance** with no axis control — so `InterVariable.ttf` supplies Regular and nothing heavier, with no static SemiBold bundled to fall back to. The mock's `.hero p b` is `font-weight:600`. The practical loss is small because the mock does not carry that emphasis on weight alone: `.hero p` is `var(--muted)` while `.hero p b` is *also* `var(--text)`, so the brightness step survives intact and does most of the work. Call sites should keep pairing `body_strong` with `TEXT` against a `MUTED` paragraph rather than relying on weight. Closing it properly means bundling a static Inter SemiBold and giving it a named family — a one-face edit to `design_tokens::bundled_fonts`.

- **Captures render at 1x while the shipped window is Retina 2x.** `pixels_per_point` is set nowhere in the crate, so `--screenshot` rasterises at one device pixel per point. Layout is faithful and the comparison against a headless-Chrome capture of the mock is like-for-like (that too is 1x at a 1440x920 window). What is *not* represented is the density the owner actually sees: hairline borders, letter-spacing and small-type weight all resolve finer on his display than in these PNGs. Judge geometry and colour from a capture; do not conclude a 1pt border looks wrong from one. A `--scale` flag is the obvious fix and is not built.

- **One figure in commit `628788a`'s body overstates its own finding, and the correction in `7e8e07c` has since gone stale in its turn.** `628788a` says the research page's CNN card "sits 2pt from the right edge at 1080 width regardless of rail state". Re-measured: at the shipped minimum `1080x720` the law reports **clean, exit 0, both rail states** — the card is below the fold and the report's default height never draws it, so the 2pt figure needs a height of `1200` or more to reproduce at all. That much `7e8e07c` already corrected. What `7e8e07c` then asserted — that the 8pt inset at `1440x920 --rail-open` "reproduces exactly" — was true when written and is no longer: the same invocation now reports **4pt**. Both commits are immutable, so the live figures live in the bullet below and this entry exists only to stop someone trusting either commit body's number.

- **The lane's right-edge defect is FIXED as of 2026-08-24, and the cause was not the one the symptom suggested.** The owner reported "Blaze adaptive touching the right side border"; the edge-inset law reproduced it at 0pt across all four size and rail combinations. The obvious reading - a missing right inset - is wrong, and a fix written to that reading changed nothing: the lane's content area has a perfectly good 28pt inset and runs x=86..1412 in a 1440pt window. The columns were escaping it two ways at once. `horizontal_top` inserts `item_spacing.x` around every explicit `COLUMN_GAP`, so each 13pt gap really cost 29pt; and a frame's rect includes its 1pt strokes, which neither `CARD_PADDING` nor the log pane's reserve had counted, putting each column a further 4pt over. `--layout-report --page lane` exits 0 at both sizes and both rail states, and the regression test is inverted to assert that rather than deleted.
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

  **The general property worth carrying**: any row that computes its children's widths from a total and places its own gaps must switch egui's automatic spacing off, or it is short by one spacing per boundary. This has now bitten twice in this crate as a measured defect (the chart legend and the result cards; the hero's two-column split was corrected in the same pass as a precaution and was never observed failing), and the failure is always the same shape — the container silently grows instead of the content clipping.
- **The landing page's appearance is unjudged.** Its geometry is checked exhaustively at four sizes plus a tall frame, its spacing rhythm was matched to the mockup's own margins, and every block it should carry is asserted present. Whether it *looks* like the approved mockup is a human judgement nobody has made, and the layout report cannot make it.
- **The landing page's win/loss tripwire will fire on the next architecture, by design.** `the_page_shows_three_losses_and_one_win` asserts exactly that ratio, and the 4/4/4 sweep is the next thing in the project's queue, so the first architecture added will break it. That sits against this file's own claim that adding an architecture is a data edit rather than a code edit, and the tension is deliberate: the assertion exists so that a data edit which quietly turns every bar warm gets a human's attention. Update the expected counts in the same change that adds the architecture, and treat a failure as a prompt rather than a defect.
- **The advantage chart's y-domain samples the noisy curve at 49 points.** At a very long horizon on an architecture with no crossover the per-pixel line can exceed that domain by up to the two arms' combined wobble, which on the residual MLP is about 0.7 s against a domain of 1.2 times a 1.5 s fee. This used to be recorded as unreachable "because the lane is fixed to attention" — the lane's own workload picker (`5c08dc8`, 2026-08-25) makes every architecture, including the residual MLP, reachable on this exact page now. Whether this risk has actually fired since the picker landed is unverified; `5c08dc8`'s own body records the y-domain defence (line clipping to the plot) as landing in the same change, so the exceedance itself may already be moot rather than merely reachable — re-check against a captured MLP frame at a long horizon before treating this as still open.
- **No page is a stub any more.** You guessed right and you guessed wrong were built on 2026-08-24; the evidence matrix and the experiment designer were replaced the same day. `render_stub_page.rs` itself is deleted (see the bullet above), not merely unreferenced.
- **The chain's and the CNN's noise bands were never measured.** They carry 0.7%, borrowed from the residual MLP's cross-round figure, and are labelled as a substitution in the data file's `noise_note`. Everything drawn from them is the right shape and the wrong amplitude.
- **Visual quality is unverified.** Layout *correctness* is checked exhaustively by `--layout-report`; whether the result is beautiful is a human judgement nobody has made yet. Say so rather than implying a design review happened.
- **The flame's fidelity is proven, its appearance is not.** The engine reproduces `design/flame/flame-lab.html` at every one of 2128 cells on four reference frames, twenty seconds apart and on two seeds, so the port is right. What nobody has judged is the *painting*: the lab draws square cells with a 1.35x font, and this app draws 0.62-aspect character cells with a 1.4x font, so glyph density and overlap differ from the lab whatever the engine does. If the flame ever looks wrong beside the lab, that geometry is the first thing to look at and the engine is the last.
- **The flame was accepted as stop-gap quality.** `design/flame/CLAUDE.md` records the owner's words: a dedicated session to perfect it is planned. This port is faithful to what was accepted, not to what it will become.
- **CLOSED 2026-08-25: the lane is no longer fixed to attention.** This bullet used to record the headline lane as pinned to one architecture with the other three reachable only headless through `--arch`. `5c08dc8` gave it `draw_workload_picker`, which rebuilds the cockpit state and eases the swap through the page-level change-fade keyed on the architecture. The advantage chart's y-domain risk the next bullet used to flag as reachable "the moment another architecture" arrives landed its own defence in the same change — lines clip to the plot, the containment the gap chart got after the owner's screenshot of its V escaping its frame (`1cdcaa7`).
- **The candidate strip and the log narration now read one timeline, as of 2026-08-24.** They used to rotate on different schedules - the strip cycling a hardcoded array every 40 steps while the log announced cut sets from the model's own events - so the two could show different plans at the same moment. `render_lane_cockpit::announced_cuts_at` takes the most recent `CandidateSwitch` event at or before the current step, and a test walks every sampling step asserting the strip draws exactly what the log last announced. That also removed the last hardcoded numbers from the page.

  **What remains open is the shape of the coupling, not its correctness.** `PlannerEvent` carries only a rendered string, so the cut set is parsed back out of the announcement text. The right fix is a structured `cuts: Vec<usize>` field on the event, and it belongs to `simulate_race_from_measured_rates`, which is shared with the headless pilot. The parse degrades safely - an unreadable or missing announcement yields `None` and the strip falls back to the framework's own plan, which is exercised by a test rather than assumed.
- **Reduced motion is honoured but only lightly tested.** The flame holds still, ignition is skipped, the atmosphere stops, and the lane keeps advancing on a 200ms tick, which is asserted. Whether the result feels right to someone who needs that setting is unjudged.
- **The arm-column title still truncates at the narrowest supported window, and so does the clock caption.** At 1080×720 with the rail expanded, "BLAZE · ADAPTIVE" clips to "BLAZE · ADAPTI" against its own badge, and the caption beside the clock now clips to "44.6 ms/st…". Both truncate rather than overlapping or painting past the card, which is the correct failure, and the caption's case was a genuine fix: it used to paint straight through the card and past the window edge, because `available_width` inside a horizontal layout reports the parent's unbounded remainder. Truncation mid-word remains a rough edge at the app's absolute floor size. Closing it properly means shrinking the badge, the title's font, or the column proportions, which is a composition decision nobody has taken. Both bounds are computed in `render_lane_cockpit::draw_one_column`.
- **The lane's two lower charts are FIXED as of 2026-08-24, and they were not collapsing - they were drawing nothing.** This entry recorded them as collapsing "to almost nothing" at 1080×720 with the rail open, observed during the typeface swap and deliberately left unattributed. Measured: the card split its height 52/22/26, so at that size the three charts were handed 63pt, 27pt and 24pt of a 122pt budget, and since each chart's own `draw` returns early below a minimum plot height (18pt for the latency strip, 24pt for the advantage chart) **both lower charts returned before painting anything at all**. An absent chart reads as a design with fewer charts in it, which is why no geometry law could see it.

  **The surplus split moved again, `710d510`, 2026-08-24, and the live ratio is 58/20/22 rather than the 52/22/26 measured above.** `apportion_chart_heights` currently reads `main: min_main + surplus * 0.58`, `latency: … + surplus * 0.20`, `advantage: … + surplus * 0.22` (`render_lane_cockpit.rs:256-258`) — verified against the source at `cc5d22f`, not restated from either commit body. The owner's screenshot showed the three arms "practically overlapping" in the cumulative chart's strip under the 52/22/26 split; two rejected alternatives are recorded at the call site: 62/16 for the race chart starved the latency strip into a sliver, and flooring the whole card's budget higher pushed the transport row below the fold at 1440×920 — a half-cut transport being strictly worse than tighter charts, the floor stayed and the weights carried the fix instead.

  The percentage split is now `render_lane_cockpit::apportion_chart_heights`, a pure function whose min-height law is swept over every budget and row height in tests. Minimums are derived from the font's row height rather than written as literals. The log pane was made to yield to the charts rather than the reverse, taking the floor size's budget from 122pt to 156pt. Three charts need about 167pt, so at the floor size exactly one is dropped **on purpose** - the advantage chart, because it restates a crossing the main chart already marks, while the latency strip is the only view showing the planner's commit as a step. Shaving six points off the minimums to fit all three was refused: this crate already has a trap about re-tuning a literal until one case passes.

- **Component-level visual fidelity against the mock was checked in this pass (2026-08-24); page-level composition was not, beyond what was already true.** Buttons, badges, the segmented speed control, the rail's easing and geometry, and letter-spacing were each compared against `design/gui-mock/blaze-gui-mockup.html`'s own CSS values and against rendered captures — see the component layer section above for what changed and why. Whether the *pages themselves* read as beautiful, beyond their components now being faithful, remains a human judgement nobody has made, unchanged from the line above.

## Place in the whole

A leaf. Nothing in the workspace depends on this crate, and it depends on nothing in the workspace. It reads numbers that `blaze-bench` and `blaze-core` produced, but it reads them from a committed JSON file rather than from those crates, which is what keeps the Burn dependency at zero and lets the app run on a machine with no GPU and no Burn checkout.

The root `CLAUDE.md` owns every measured result and the design record that produced this crate; `crates/CLAUDE.md` owns the boundary between the workspace members.
