//! The headline lane: three arms racing on the workload where the winning plan is
//! one no setting of the framework can express.
//!
//! Layout, top to bottom: a provenance strip that never lets the viewer forget the
//! race is replayed arithmetic, three arm columns, the cumulative chart, the
//! advantage chart, and the transport controls.
//!
//! **The prose descriptions are not decoration and must not be dropped.** Each column
//! carries two lines of plain language saying what that arm is doing and why. The log
//! pane underneath is supplementary: it is texture and evidence, and a viewer who
//! reads none of it still understands the race from the descriptions alone.

use crate::design_tokens::{
    BLAZE, DIM, FLAME_1, GLYPH_SEP, MUTED, PANEL2, STOCK_A, TEXT, body, card, card_warm,
    display, log_pane, mono,
};
use crate::draw_advantage_over_best_stock_chart;
use crate::draw_badge::{BadgeTone, badge_size, draw_badge};
use crate::draw_button::{self, ButtonKind, draw_button};
use crate::draw_cumulative_race_chart::{self, arm_colour, forecast_horizon};
use crate::draw_letter_spaced_label::{draw_letter_spaced_label, draw_letter_spaced_label_bounded, em_spacing};
use crate::draw_speed_selector::draw_speed_selector;
use crate::draw_step_latency_chart;
use crate::place_row_with_left_and_right::{place_row, text_width};
use crate::simulate_race_from_measured_rates::{
    Arm, LOG_EVERY_STEPS, PlannerPhase, RaceModel, TrainerLogLine,
};
use egui::{Align, Align2, Color32, CornerRadius, Layout, Pos2, Rect, Sense, Stroke, StrokeKind, Ui, Vec2};
use std::collections::VecDeque;

/// How a log line is coloured. Routine trainer output recedes; planner narration
/// steps forward; the two milestones are the only warm lines in the pane.
#[derive(Clone, Copy, PartialEq)]
enum LineKind {
    Routine,
    PlannerNarration,
    Milestone,
}

#[derive(Clone)]
struct LogEntry {
    text: String,
    kind: LineKind,
}

const LOG_CAPACITY: usize = 60;

/// Everything the cockpit needs to keep between frames. The race itself keeps no
/// history: only the current step, plus the log panes, which are bounded ring
/// buffers. That is what lets the run be genuinely endless.
pub struct LaneCockpitState {
    pub model: RaceModel,
    pub step: f64,
    pub playing: bool,
    pub speed: f64,
    /// The date the bundled rates were measured, carried in from the data file's
    /// provenance rather than written into the chrome as a literal. The literal was
    /// the same string in two places, and the copy in the chrome is the one nobody
    /// would remember to move.
    measured_on: String,
    logged_to: u64,
    logs: [VecDeque<LogEntry>; 3],
}

impl LaneCockpitState {
    pub fn new(model: RaceModel, measured_on: String) -> Self {
        Self {
            model,
            step: 0.0,
            playing: true,
            speed: 5.0,
            measured_on,
            logged_to: 0,
            logs: [VecDeque::new(), VecDeque::new(), VecDeque::new()],
        }
    }

    fn slot(arm: Arm) -> usize {
        match arm {
            Arm::StockFull => 0,
            Arm::StockNone => 1,
            Arm::Blaze => 2,
        }
    }

    pub fn restart(&mut self) {
        self.step = 0.0;
        self.logged_to = 0;
        for log in &mut self.logs {
            log.clear();
        }
    }

    /// Advances the simulated clock by real elapsed seconds.
    ///
    /// The mapping is deliberate: at 1x, one second of wall clock buys one second of
    /// simulated training on the framework's own plan. Every arm then advances the
    /// same number of steps, which is what makes the columns comparable at all.
    pub fn advance(&mut self, dt_seconds: f64) {
        if !self.playing {
            return;
        }
        let reference_step_seconds = self.model.architecture().stock_full_ms / 1000.0;
        // Cap the slice so a stalled window does not jump the run forward by minutes.
        let dt = dt_seconds.clamp(0.0, 0.25);
        self.step += dt * self.speed / reference_step_seconds;
        self.drain_log_windows();
    }

    fn drain_log_windows(&mut self) {
        let reached = self.step.floor() as u64;
        // Bound the catch-up so a huge speed setting cannot spend a frame writing
        // thousands of log lines that are immediately evicted from a 60-line buffer.
        let mut windows_left = 40;
        while self.logged_to + LOG_EVERY_STEPS <= reached && windows_left > 0 {
            let from = self.logged_to;
            let to = from + LOG_EVERY_STEPS;
            for event in self.model.events_between(from as f64, to as f64) {
                self.push(
                    Arm::Blaze,
                    LogEntry {
                        text: event.text.clone(),
                        kind: if event.kind.is_milestone() {
                            LineKind::Milestone
                        } else {
                            LineKind::PlannerNarration
                        },
                    },
                );
            }
            for arm in Arm::ALL {
                let line: TrainerLogLine = self.model.log_line(arm, to);
                self.push(arm, LogEntry { text: line.render(), kind: LineKind::Routine });
            }
            self.logged_to = to;
            windows_left -= 1;
        }
        if windows_left == 0 {
            // Skipped ahead. Resync rather than crawling, so the panes stay live.
            self.logged_to = reached - reached % LOG_EVERY_STEPS;
        }
    }

    fn push(&mut self, arm: Arm, entry: LogEntry) {
        let log = &mut self.logs[Self::slot(arm)];
        log.push_back(entry);
        while log.len() > LOG_CAPACITY {
            log.pop_front();
        }
    }
}

/// Vertical gap between two charts sharing the card.
const CHART_GAP: f32 = 8.0;

/// How the card's vertical budget is split between the three charts, and which of them
/// are drawn at all.
///
/// `None` means the chart is deliberately dropped because the card is too short to
/// draw it legibly, which is a different thing from drawing it badly.
#[derive(Debug, Clone, Copy, PartialEq)]
struct ChartHeights {
    main: f32,
    latency: Option<f32>,
    advantage: Option<f32>,
}

impl ChartHeights {
    fn drawn(&self) -> usize {
        1 + self.latency.is_some() as usize + self.advantage.is_some() as usize
    }

    /// Total vertical space the apportionment consumes, gaps included.
    fn total(&self) -> f32 {
        self.main
            + self.latency.map_or(0.0, |h| h + CHART_GAP)
            + self.advantage.map_or(0.0, |h| h + CHART_GAP)
    }
}

/// The smallest area each chart can be given and still say what it exists to say.
///
/// **Derived from the font's own row height rather than written as literals**, because
/// every hardcoded height reserve in this page has already turned out to be a claim
/// about a typeface, and all of them came due at once when the bundled faces landed.
/// Each figure is the chart's axis furniture plus the rows of labels it must fit:
/// the cumulative chart reserves 8pt above and 20pt below its plot and wants room for
/// a couple of y ticks; the latency strip reserves 13pt for its header and 2pt below,
/// and labels its fastest and slowest rate; the advantage chart reserves 14pt and 4pt
/// and carries a zero line with a tick either side.
fn minimum_chart_heights(row_height: f32) -> (f32, f32, f32) {
    (
        28.0 + 3.2 * row_height,
        15.0 + 1.8 * row_height,
        18.0 + 2.2 * row_height,
    )
}

/// Splits the card's height between the three charts, dropping the least load-bearing
/// ones rather than letting every chart starve together.
///
/// **This replaces a fixed 52/22/26 percentage split**, which is where the lane's
/// "two lower charts collapse to almost nothing at 1080x720 with the rail open" came
/// from. A percentage of a starved budget is still starved: measured at that size the
/// three charts were handed 63pt, 27pt and 24pt of a 122pt budget, and since each
/// chart's own draw call returns early below a minimum plot height, the latency and
/// advantage charts drew *nothing whatsoever*. Silence is the worst available failure
/// here, because an absent chart looks like a design with two charts in it.
///
/// The order things are given up in is a judgement and is recorded as one. The
/// cumulative chart is never dropped: it is the page's whole argument. The advantage
/// chart goes first, because it restates a crossing the main chart already marks with
/// a diamond and labels. The latency strip survives longer because it is the only view
/// that shows the planner's commit as a step rather than as a change of slope, and the
/// only one where the measured step-to-step spread appears at its true amplitude.
///
/// Surplus above the minimums is shared in the proportions the full-size card uses, so
/// a roomy window looks exactly as it did before this function existed.
fn apportion_chart_heights(budget: f32, row_height: f32) -> ChartHeights {
    let (min_main, min_latency, min_advantage) = minimum_chart_heights(row_height);

    let all_three = min_main + min_latency + min_advantage + CHART_GAP * 2.0;
    let two = min_main + min_latency + CHART_GAP;

    if budget >= all_three {
        let surplus = budget - all_three;
        ChartHeights {
            main: min_main + surplus * 0.52,
            latency: Some(min_latency + surplus * 0.22),
            advantage: Some(min_advantage + surplus * 0.26),
        }
    } else if budget >= two {
        let surplus = budget - two;
        ChartHeights {
            main: min_main + surplus * 0.7,
            latency: Some(min_latency + surplus * 0.3),
            advantage: None,
        }
    } else {
        // Everything that is left, to the one chart that must survive. It may still be
        // below its own legible minimum on a pathologically small window, and that is
        // honest: there is nothing left to give it.
        ChartHeights { main: budget.max(0.0), latency: None, advantage: None }
    }
}

/// Height reserved for the three arm columns. Fixed rather than derived, because the
/// log pane inside them has a fixed height and the rest of the column is a known
/// stack: deriving it would make the charts below jitter as the text changed.
const COLUMN_HEIGHT: f32 = 300.0;
const CONTROLS_HEIGHT: f32 = 40.0;
const COLUMN_GAP: f32 = 13.0;

/// What a `design_tokens` frame costs horizontally beyond the content inside it: its
/// two 1pt strokes.
///
/// **A frame's rect includes its stroke, and every width reserve in this page used to
/// ignore that.** It is small and it compounds: the log pane reserved `inner - 22` for
/// a frame whose margin is `symmetric(11, 8)`, which comes back as `inner + 2` once the
/// stroke is counted, growing the column's content past the width it was given, which
/// in turn grew the arm card by another 2. Three columns each 4pt over budget put the
/// row 12pt past a content area that genuinely had a 28pt right inset to give.
const FRAME_STROKE: f32 = 2.0;

/// Left and right inner margin of a card plus its stroke, from `design_tokens::card`
/// (`Margin::symmetric(16, 14)` and a 1pt stroke).
const CARD_PADDING: f32 = 32.0 + FRAME_STROKE;

/// Left and right inner margin of the log pane plus its stroke, from
/// `design_tokens::log_pane` (`Margin::symmetric(11, 8)` and a 1pt stroke).
const LOG_PANE_PADDING: f32 = 22.0 + FRAME_STROKE;

/// Top and bottom inner margin of a card plus its stroke.
const CARD_VERTICAL_PADDING: f32 = 28.0 + FRAME_STROKE;

pub fn render(ui: &mut Ui, state: &mut LaneCockpitState, reduced_motion: bool) {
    let dt = ui.input(|i| i.stable_dt).min(0.25) as f64;
    state.advance(dt);
    if state.playing {
        // Reduced motion stills the decoration, never the content. Skipping the
        // repaint entirely here froze the race itself: the clocks stopped and the
        // planner never settled until the viewer happened to move the mouse, which is
        // a stopped app rather than a calm one. Under reduced motion the run still
        // advances, just at a rate that reads as a ticking number instead of an
        // animation.
        if reduced_motion {
            ui.ctx().request_repaint_after(std::time::Duration::from_millis(200));
        } else {
            ui.ctx().request_repaint();
        }
    }

    // Measured once, here, where the surrounding layout is still top-down. Every
    // width below is derived from this number and passed down explicitly.
    //
    // `ui.available_width()` must never be read inside a horizontal layout: it reports
    // the parent's remaining space, which is effectively unbounded, and that single
    // mistake is what previously stretched the three columns to a combined 4617pt in
    // a 1440pt window and dragged the charts out with them.
    let content_width = ui.available_width();
    let content_height = ui.available_height();

    // **The log pane is the lane's only elastic row, so it is what absorbs a short
    // window.** Everything else in an arm column is a single line of real content
    // whose height the fonts decide; the log is a scrolling tail where showing two
    // fewer lines costs nothing. At 1440x920 this evaluates to the full 140pt the
    // mock specifies, and it only starts giving ground below roughly 820pt of content
    // height. Deriving it is what stopped the lane overflowing when the bundled faces
    // landed: Inter is wider than Ubuntu-Light, the column descriptions wrap to more
    // lines at the narrowest supported window, and the arm-column card grew from 300pt
    // to 366pt on content alone - pushing the transport row off the bottom of a
    // 1080x720 window with the rail open, which is the one size this lane has never
    // had slack at.
    // The subtrahend is what the rest of the page costs before the log pane gets a
    // say, and it is deliberately larger than the height of everything above the
    // charts: the charts have a legibility floor of their own (see
    // `apportion_chart_heights`) and the log is the row that must yield to it. The old
    // 560/96 pair had the priority the other way round, so at 1080x720 with the rail
    // open the log kept 116pt while the two lower charts were starved past their own
    // early-return thresholds and drew nothing at all.
    let log_height = (content_height - 600.0).clamp(64.0, 140.0);

    ui.vertical(|ui| {
        ui.set_width(content_width);
        draw_provenance_strip(ui, state);
        ui.add_space(10.0);
        draw_arm_columns(ui, state, content_width, log_height);
        ui.add_space(10.0);
        let header_and_columns = ui.min_rect().height();
        let remaining = (content_height - header_and_columns - 10.0).max(180.0);
        draw_charts_and_controls(ui, state, content_width, remaining);
    });
}

fn draw_provenance_strip(ui: &mut Ui, state: &LaneCockpitState) {
    let arch = state.model.architecture();
    // Two rows rather than one.
    //
    // The mockup put the title, the shape and the simulation note on a single line.
    // Measured on the real window they do not fit: the note alone is about 790pt of
    // monospace and the title and shape take another 630, against 1384pt of usable
    // width. The right-aligned note drew straight over the shape text.
    ui.horizontal(|ui| {
        ui.label(
            egui::RichText::new("The plan Burn cannot pick")
                .font(display(23.0))
                .color(TEXT),
        );
        ui.add_space(12.0);
        ui.label(
            egui::RichText::new(format!("{} {GLYPH_SEP} Apple M5", arch.shape))
                .font(mono(11.5))
                .color(MUTED),
        );
    });
    ui.add_space(3.0);
    // The honesty contract, in the chrome, on the page a viewer looks at longest.
    // Nothing here ran on a GPU and the app never lets that slide.
    ui.label(
        egui::RichText::new(format!(
            "SIMULATED from rates measured {} {GLYPH_SEP} zero GPU cost {GLYPH_SEP} loss identical across arms: fusion changes time, never mathematics",
            state.measured_on
        ))
        .font(mono(10.5))
        .color(DIM),
    );
    // The other half of the honesty contract - that the lines wobble inside a
    // measured band, and that the wobble itself is synthesised - is painted onto the
    // advantage chart's header instead of getting a row here. Two measurements sent
    // it there. Appended to the line above it ran past the column and, being a
    // non-wrapping label, widened its own parent until the chart card's right border
    // sat 7pt outside a 1440pt window. Given its own row it fitted at 1440x920 and
    // pushed the transport controls off the bottom at 1080x720 with the rail open,
    // which is the enforced minimum size. The lane is a fixed single screen with no
    // spare rows in it; a claim that belongs to the charts can be painted on the
    // charts, where it costs no layout at all.
}

fn draw_arm_columns(ui: &mut Ui, state: &mut LaneCockpitState, content_width: f32, log_height: f32) {
    let leader = if state.step > 30.0 { Some(state.model.leader(state.step)) } else { None };
    // The adaptive column earns more room: it is the only one whose contents change.
    let unit = (content_width - COLUMN_GAP * 2.0) / 3.22;
    let widths = [unit, unit, unit * 1.22];

    let inherited_spacing = ui.spacing().item_spacing;
    ui.horizontal_top(|ui| {
        // **The row places its own gaps, so egui must not add any of its own.**
        //
        // This is what put the third arm column flush against the right window edge at
        // every supported size and rail state, and it is the same defect class the
        // legend row already carries a note about: egui inserts `item_spacing.x`
        // between *every* pair of items, and `add_space` is itself an item. So each
        // 13pt `COLUMN_GAP` was actually costing 8 + 13 + 8 = 29pt, the three columns
        // consumed about 58pt more than the `content_width` they were sized to fill,
        // and the overflow ran straight past the content area's own 28pt right inset.
        //
        // Measured rather than reasoned: the content area is x=86..1412 in a 1440pt
        // window, so the inset genuinely exists and the columns were escaping it. The
        // widths below are computed to sum to `content_width` exactly, which is only
        // true if nothing else is inserted between them.
        ui.spacing_mut().item_spacing.x = 0.0;
        for (i, arm) in Arm::ALL.into_iter().enumerate() {
            let is_leader = leader == Some(arm);
            let frame = if is_leader { card_warm(0.75) } else { card() };
            let width = widths[i];
            // `allocate_ui_with_layout` rather than `scope`: a scope inherits the
            // surrounding horizontal layout, so every widget in the column would be
            // placed beside the last one instead of beneath it.
            ui.allocate_ui_with_layout(
                Vec2::new(width, COLUMN_HEIGHT),
                Layout::top_down(Align::LEFT),
                |ui| {
                    // Zeroed on the row so the three columns sum to `content_width`
                    // exactly; restored here so the zero never reaches a column's own
                    // internals, where the ordinary rhythm between a clock and its
                    // caption is wanted.
                    ui.spacing_mut().item_spacing = inherited_spacing;
                    ui.set_width(width);
                    frame.show(ui, |ui| {
                        // Floored at zero rather than assumed positive: the offscreen
                        // instrument's own smoke test renders this page at 320x240,
                        // where three columns leave less width than one card's padding,
                        // and egui panics outright on a negative width.
                        let inner = (width - CARD_PADDING).max(0.0);
                        ui.set_width(inner);
                        ui.set_min_height(COLUMN_HEIGHT - 28.0);
                        draw_one_column(ui, state, arm, is_leader, inner, log_height);
                    });
                },
            );
            if i < Arm::ALL.len() - 1 {
                ui.add_space(COLUMN_GAP);
            }
        }
    });
}

fn draw_one_column(
    ui: &mut Ui,
    state: &LaneCockpitState,
    arm: Arm,
    is_leader: bool,
    inner: f32,
    log_height: f32,
) {
    let model = &state.model;
    let step = state.step;

    let badge_dims = badge_size(ui, arm.badge());
    // Mirrors `place_row`'s own internal clamp so the reserved title width agrees
    // with the row it is actually about to share, rather than assuming the badge
    // gets its full natural width. At the narrowest supported window the title is
    // wider than what is left over, and a letter-spaced run cannot wrap the way a
    // plain `ui.label` would have — so it is bounded and truncates instead of
    // painting over the badge.
    let right_width = badge_dims.x.clamp(0.0, (inner - 40.0).max(0.0));
    let title_max_width = (inner - right_width - 6.0).max(0.0);
    place_row(
        ui,
        inner,
        badge_dims.y.max(16.0),
        badge_dims.x,
        |ui: &mut Ui| {
            // `.col .who{letter-spacing:.05em}`.
            draw_letter_spaced_label_bounded(ui, arm.title(), mono(11.5), TEXT, em_spacing(11.5, 0.05), title_max_width);
        },
        |ui: &mut Ui| {
            let tone = if arm == Arm::Blaze { BadgeTone::Blaze } else { BadgeTone::Neutral };
            draw_badge(ui, arm.badge(), tone);
        },
    );

    ui.add_space(6.0);
    ui.horizontal(|ui| {
        ui.label(
            egui::RichText::new(format!("{:.2} s", model.cumulative_seconds(arm, step)))
                .font(display(27.0))
                .color(if is_leader { FLAME_1 } else { TEXT }),
        );
        ui.add_space(8.0);
        ui.label(egui::RichText::new(rate_caption(model, arm, step)).font(mono(11.5)).color(MUTED));
    });

    ui.add_space(6.0);
    draw_plan_strip(ui, state, arm, inner);
    ui.add_space(6.0);

    // Two lines of plain prose. The log pane below is supplementary to this, never a
    // replacement for it, so it is given a fixed height and never squeezed out.
    ui.scope(|ui| {
        ui.set_width(inner);
        ui.set_min_height(46.0);
        ui.add(
            egui::Label::new(
                egui::RichText::new(column_description(model, arm, step))
                    .font(body(11.5))
                    .color(MUTED),
            )
            .wrap(),
        );
    });

    ui.add_space(6.0);
    draw_log_pane(ui, state, arm, inner, log_height);
}

fn rate_caption(model: &RaceModel, arm: Arm, step: f64) -> String {
    match arm {
        Arm::Blaze => match model.planner_phase(step) {
            PlannerPhase::Warming => "warming".to_string(),
            PlannerPhase::Sampling => format!(
                "sampling {GLYPH_SEP} {:.1} ms/step avg",
                model.architecture().blaze.sampling_avg_ms
            ),
            PlannerPhase::Settled => format!(
                "{:.1} ms/step {GLYPH_SEP} settled",
                model.architecture().blaze.settled_ms
            ),
        },
        _ => format!("{:.1} ms/step", model.rate_ms(arm)),
    }
}

/// The two-line description under each clock, which changes with the planner's state
/// so the adaptive column explains itself as it goes.
fn column_description(model: &RaceModel, arm: Arm, step: f64) -> String {
    let arch = model.architecture();
    match arm {
        Arm::StockFull => "Everything fused into one kernel, committed before the first step and never reconsidered. Fast here. Wrong on other architectures.".to_string(),
        Arm::StockNone => format!(
            "Every operation left alone. {} kernel launches and the memory round trips between them, paid again on every single step.",
            arch.op_count
        ),
        Arm::Blaze => match model.planner_phase(step) {
            PlannerPhase::Warming => "Waiting for the silicon to warm before comparing anything. No candidate is judged cold, because a cold measurement is a wrong one.".to_string(),
            PlannerPhase::Sampling => "Running candidate partitions on real training steps and timing them. These steps still train the model, so the cost is only the difference between plans.".to_string(),
            PlannerPhase::Settled => format!(
                "Committed to {}: {}. Output is bit-identical to the framework's plan, so the speed is free.",
                arch.blaze.decision, arch.blaze.winning_cut_label
            ),
        },
    }
}

/// The operation strip: one lit block per fused group, with gaps where the plan cuts.
///
/// Blaze's strip redraws while sampling, cycling through the candidate cut sets, and
/// settles onto the winner with a warm glow. That movement is the clearest signal in
/// the whole page that something is being searched rather than assumed.
fn draw_plan_strip(ui: &mut Ui, state: &LaneCockpitState, arm: Arm, inner: f32) {
    let arch = state.model.architecture();
    let ops = arch.op_count;
    let (cuts, label, settled) = match arm {
        Arm::StockFull => (Vec::new(), "one welded kernel".to_string(), true),
        Arm::StockNone => ((1..ops).collect::<Vec<_>>(), format!("{ops} kernels, every step"), true),
        Arm::Blaze => match state.model.planner_phase(state.step) {
            PlannerPhase::Warming => (Vec::new(), "watching step times settle".to_string(), false),
            PlannerPhase::Sampling => {
                const CANDIDATES: [&[usize]; 7] =
                    [&[2], &[5], &[2, 5], &[4], &[7], &[4, 7], &[3]];
                let which = ((state.step / 40.0) as usize) % CANDIDATES.len();
                (CANDIDATES[which].to_vec(), "candidate under test".to_string(), false)
            }
            PlannerPhase::Settled => (
                arch.blaze.winning_cuts.clone(),
                "the winner, a cut the framework cannot make".to_string(),
                true,
            ),
        },
    };

    let height = 15.0;
    // The label sits to the right of the blocks, so the blocks get what is left after
    // reserving room for it. Reserved by measuring the label rather than by a
    // constant: "watching step times settle" is 157pt, and a guessed 90pt reservation
    // pushed it off the right edge of the window whenever the rail was expanded.
    let label_width = text_width(ui, &label, mono(10.0));
    let (response, painter) = ui.allocate_painter(Vec2::new(inner, height), Sense::hover());
    let rect = response.rect;
    // `clamp(24.0, inner)` panics the instant `inner` drops below 24pt, which a
    // pathologically small capture (the offscreen instrument's own smoke test runs
    // one at 320x240) does reach: three arm columns inside that width leave `inner`
    // well under the floor. The floor is a legibility target, not a legal minimum, so
    // its own upper bound is never allowed to exceed `inner`.
    let inner_floor = inner.max(0.0);
    let strip_width = (inner - label_width - 8.0).clamp(24.0_f32.min(inner_floor), inner_floor);
    let gap = 4.0;

    // Group consecutive operations between cuts into blocks.
    let mut boundaries = cuts.clone();
    boundaries.sort_unstable();
    boundaries.dedup();
    let mut groups: Vec<(usize, usize)> = Vec::new();
    let mut start = 0usize;
    for cut in boundaries.iter().copied().filter(|c| *c > 0 && *c < ops) {
        groups.push((start, cut));
        start = cut;
    }
    groups.push((start, ops));

    let total_gap = gap * (groups.len().saturating_sub(1)) as f32;
    let per_op = ((strip_width - total_gap) / ops as f32).max(2.0);
    // The no-fusion arm draws its blocks cold. In the mockup every plan block is a
    // `pb` and only the fused ones carry `pb lit`, so the arm that fuses nothing is
    // the one that never lights. This read `arm != Arm::StockNone || true`, which is
    // always true and is a deny-level clippy failure; the dimming survived only
    // because the branch below repeated the same test. Both now go through this.
    let lit = arm != Arm::StockNone;
    let mut x = rect.left();
    for (from, to) in &groups {
        let w = per_op * (to - from) as f32;
        let block = Rect::from_min_size(Pos2::new(x, rect.top()), Vec2::new(w, height));
        let (fill, stroke) = if settled && arm == Arm::Blaze {
            (Color32::from_rgba_unmultiplied(0xF6, 0x82, 0x1F, 0x40), Stroke::new(1.0, BLAZE))
        } else if lit {
            (Color32::from_rgba_unmultiplied(0xF6, 0x82, 0x1F, 0x2E), Stroke::new(1.0, BLAZE))
        } else {
            (PANEL2, Stroke::new(1.0, DIM))
        };
        painter.rect(block, CornerRadius::same(3), fill, stroke, StrokeKind::Inside);
        x += w + gap;
    }

    painter.text(
        Pos2::new(rect.left() + strip_width + 8.0, rect.center().y),
        Align2::LEFT_CENTER,
        label,
        mono(10.0),
        DIM,
    );
}

fn draw_log_pane(ui: &mut Ui, state: &LaneCockpitState, arm: Arm, inner: f32, log_height: f32) {
    let entries = &state.logs[LaneCockpitState::slot(arm)];
    log_pane().show(ui, |ui| {
        ui.set_width((inner - LOG_PANE_PADDING).max(0.0));
        ui.set_height(log_height);
        egui::ScrollArea::vertical()
            .max_height(140.0)
            .auto_shrink([false, false])
            .stick_to_bottom(true)
            .id_salt(("log", arm.key()))
            .show(ui, |ui| {
                ui.spacing_mut().item_spacing.y = 1.0;
                if entries.is_empty() {
                    ui.label(egui::RichText::new("waiting for the first step").font(mono(10.3)).color(DIM));
                }
                for entry in entries {
                    let colour = match entry.kind {
                        LineKind::Routine => DIM,
                        LineKind::PlannerNarration => BLAZE,
                        LineKind::Milestone => FLAME_1,
                    };
                    ui.label(egui::RichText::new(&entry.text).font(mono(10.3)).color(colour));
                }
            });
    });
}

fn draw_charts_and_controls(
    ui: &mut Ui,
    state: &mut LaneCockpitState,
    content_width: f32,
    height: f32,
) {
    // The transport row's height is measured from the button component rather than
    // taken from CONTROLS_HEIGHT, which was a constant asserting what the row used to
    // cost in Ubuntu-Light. See `draw_button::button_height` for what that cost when
    // the bundled faces landed.
    let controls_height = draw_button::button_height(ui, ButtonKind::Compact).max(24.0) + 10.0;
    let card_height = (height - controls_height - 8.0).max(160.0);
    let inner = content_width - CARD_PADDING;

    card().show(ui, |ui| {
        ui.set_width(inner);
        ui.set_height(card_height - 28.0);

        // What the legend row actually consumes, item by item, rather than a formula
        // that approximates it.
        //
        // The previous version reserved `13 + 10 + 8` per entry and under-counted by
        // about 22pt, because egui inserts `item_spacing.x` between *every* pair of
        // widgets and each entry is two widgets: a swatch and a label. It fitted only
        // because the header on the left had slack to give. Renaming one entry from
        // "forecast" to "exact model" spent the last of that slack, the legend
        // overflowed the rectangle reserved for it, and the overflow expanded the
        // whole chart card to 1363pt in a 1326pt column, putting its right border
        // 7pt off a 1440pt window. Nothing clipped and nothing looked broken; the
        // border was simply not drawn. The layout report is what caught it.
        let spacing = ui.spacing().item_spacing.x;
        const SWATCH_WIDTH: f32 = 13.0;
        const GAP_AFTER_ENTRY: f32 = 10.0;
        let names = ["stock full", "stock none", "blaze", "exact model"];
        let legend_width = names
            .iter()
            .map(|n| SWATCH_WIDTH + spacing + text_width(ui, n, mono(10.5)) + spacing)
            .sum::<f32>()
            + GAP_AFTER_ENTRY * (names.len() - 1) as f32;
        // Measured, not asserted. An 18pt literal was true in Ubuntu-Light and became
        // an under-reservation the moment the bundled faces landed: the row grew, the
        // card grew with it, and the transport row below was pushed off the bottom of
        // a 1080x720 window. Same defect class as the legend's width, other axis.
        let header_row_height = ui.painter().fonts_mut(|f| f.row_height(&mono(11.0))).max(18.0);
        place_row(
            ui,
            inner,
            header_row_height,
            legend_width,
            |ui: &mut Ui| {
                // `.ch-head h3{letter-spacing:.08em}`.
                draw_letter_spaced_label(ui, "CUMULATIVE TRAINING TIME", mono(11.0), MUTED, em_spacing(11.0, 0.08));
            },
            |ui: &mut Ui| {
                // In reading order, matching the order the three lines are introduced
                // everywhere else in the app.
                for (arm, name) in [
                    (Arm::StockFull, "stock full"),
                    (Arm::StockNone, "stock none"),
                    (Arm::Blaze, "blaze"),
                ] {
                    legend_swatch(ui, arm_colour(arm), name);
                    ui.add_space(10.0);
                }
                // Named for the contrast rather than for itself: the dashed line is
                // the exact arithmetic and the solid ones are that arithmetic wearing
                // the machine's measured step-to-step spread. A legend entry reading
                // "forecast" left a viewer no way to know why one line is smooth.
                legend_swatch(ui, DIM, "exact model");
            },
        );

        // Three charts inside the card the two used to share, rather than a third row
        // on the page. The lane is a fixed single screen and has no spare row: adding
        // one was measured pushing the transport controls off the bottom at 1080x720
        // with the rail open. Re-apportioning a height that already exists costs
        // nothing and keeps all three on one x-domain, so a viewer can drop a vertical
        // line through the settle step and see it in every view at once.
        // The card places its own vertical gaps, for the same reason the column row
        // does: egui inserts `item_spacing.y` between every pair of items, so a budget
        // computed as if the charts sit flush would be overspent by however many gaps
        // the layout silently added, and the overspend lands as an overflowing card
        // rather than as a visible error.
        ui.spacing_mut().item_spacing.y = 0.0;
        let charts_height =
            (card_height - CARD_VERTICAL_PADDING - header_row_height - CHART_GAP).max(0.0);
        // The charts' minimums are set by the font *they* label their axes in, which is
        // `mono(9.5)`, not by the `mono(11.0)` the card header uses. Passing the header
        // row here inflated every minimum by nearly half and dropped a chart the card
        // had ample room for.
        let chart_label_row = ui.painter().fonts_mut(|f| f.row_height(&mono(9.5)));
        let heights = apportion_chart_heights(charts_height, chart_label_row);
        ui.add_space(CHART_GAP);

        // Explicit sizes throughout: the allocated rect is the chart's area, and both
        // dimensions come from numbers computed above rather than from whatever space
        // a surrounding layout happens to report.
        let (main_response, main_painter) =
            ui.allocate_painter(Vec2::new(inner, heights.main), Sense::hover());
        draw_cumulative_race_chart::draw(
            &main_painter,
            main_response.rect,
            &state.model,
            state.step,
        );

        let horizon = forecast_horizon(&state.model, state.step);

        if let Some(latency_height) = heights.latency {
            ui.add_space(CHART_GAP);
            let (latency_response, latency_painter) =
                ui.allocate_painter(Vec2::new(inner, latency_height), Sense::hover());
            draw_step_latency_chart::draw(
                &latency_painter,
                latency_response.rect,
                &state.model,
                state.step,
                horizon,
            );
        }

        if let Some(advantage_height) = heights.advantage {
            ui.add_space(CHART_GAP);
            let (adv_response, adv_painter) =
                ui.allocate_painter(Vec2::new(inner, advantage_height), Sense::hover());
            draw_advantage_over_best_stock_chart::draw(
                &adv_painter,
                adv_response.rect,
                &state.model,
                state.step,
                horizon,
            );
        }
    });

    ui.add_space(8.0);
    draw_controls(ui, state, content_width);
}

fn legend_swatch(ui: &mut Ui, colour: Color32, name: &str) {
    let (response, painter) = ui.allocate_painter(Vec2::new(13.0, 10.0), Sense::hover());
    let r = response.rect;
    painter.line_segment(
        [Pos2::new(r.left(), r.center().y), Pos2::new(r.right(), r.center().y)],
        Stroke::new(3.0, colour),
    );
    ui.label(egui::RichText::new(name).font(mono(10.5)).color(MUTED));
}

fn draw_controls(ui: &mut Ui, state: &mut LaneCockpitState, content_width: f32) {
    // Read before the closures, because the left side takes `state` mutably.
    let (readout, readout_colour) = forecast_readout(&state.model, state.step);
    let readout_width = text_width(ui, &readout, mono(11.5));
    let row_height = draw_button::button_height(ui, ButtonKind::Compact).max(24.0);
    place_row(
        ui,
        content_width,
        row_height,
        readout_width,
        |ui: &mut Ui| {
            // `.controls .btn` for Pause/Restart, and `.speed` — one bordered
            // container holding borderless segments — for the rate. Three separate
            // `ui.button`/`ui.selectable_label` calls previously shared no border at
            // all, which is not what the mock draws.
            let label = if state.playing { "Pause" } else { "Play" };
            if draw_button(ui, label, ButtonKind::Compact).clicked() {
                state.playing = !state.playing;
            }
            ui.add_space(8.0);
            if let Some(speed) = draw_speed_selector(ui, &[(1.0, "1x"), (5.0, "5x"), (25.0, "25x")], state.speed) {
                state.speed = speed;
            }
            ui.add_space(8.0);
            if draw_button(ui, "Restart", ButtonKind::Compact).clicked() {
                state.restart();
            }
        },
        |ui: &mut Ui| {
            ui.label(egui::RichText::new(readout).font(mono(11.5)).color(readout_colour));
        },
    );
}

/// The live forecast line, which is a promise before the crossover and a report after
/// it. On an architecture with no crossover it says so plainly rather than going blank.
fn forecast_readout(model: &RaceModel, step: f64) -> (String, Color32) {
    match model.crossover_step_vs_best_stock() {
        Some(n) if step < n => (
            format!("forecast: blaze leads from step {}", n.ceil() as u64),
            MUTED,
        ),
        Some(_) => (
            format!(
                "blaze ahead, the gap grows {:.1} ms every step",
                model.advantage_gain_ms_per_step()
            ),
            FLAME_1,
        ),
        None => (
            format!(
                "blaze matched the best stock plan and stays {:.2} s behind it, which is the whole fee",
                -model.advantage_seconds(step)
            ),
            STOCK_A,
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::load_measured_rates::MeasuredRates;

    fn state(key: &str) -> LaneCockpitState {
        let r = MeasuredRates::load_embedded();
        LaneCockpitState::new(
            RaceModel::new(r.architecture(key).unwrap().clone()),
            r.provenance.measured.clone(),
        )
    }

    /// The min-height law. A chart is either drawn at a size it can be read at, or
    /// deliberately not drawn: what must never happen again is the third state the lane
    /// actually shipped, where a chart is allocated 24pt, returns early from its own
    /// draw call, and leaves a silent gap that reads as a design with fewer charts in
    /// it.
    #[test]
    fn a_chart_is_either_legible_or_deliberately_absent_at_every_possible_budget() {
        for row_tenths in 80..200 {
            let row = row_tenths as f32 / 10.0;
            let (min_main, min_latency, min_advantage) = minimum_chart_heights(row);
            for budget_pt in 0..900 {
                let budget = budget_pt as f32;
                let h = apportion_chart_heights(budget, row);

                if let Some(latency) = h.latency {
                    assert!(
                        latency >= min_latency,
                        "budget {budget} row {row}: latency drawn at {latency}, below its \
                         {min_latency} minimum - this is the starvation the law exists to stop"
                    );
                    assert!(
                        h.main >= min_main,
                        "budget {budget} row {row}: latency kept while the main chart was \
                         starved to {}, so the priority order inverted",
                        h.main
                    );
                }
                if let Some(advantage) = h.advantage {
                    assert!(
                        advantage >= min_advantage,
                        "budget {budget} row {row}: advantage drawn at {advantage}, below its \
                         {min_advantage} minimum"
                    );
                    assert!(
                        h.latency.is_some(),
                        "budget {budget} row {row}: advantage kept while latency was dropped, \
                         which is not the recorded priority order"
                    );
                }
                // Never overspend the card it was given.
                assert!(
                    h.total() <= budget + 1e-3,
                    "budget {budget} row {row}: apportioned {} across {} charts, overspending \
                     the card",
                    h.total(),
                    h.drawn()
                );
            }
        }
    }

    /// The two sizes the app actually supports, pinned with the budgets measured on
    /// them, because the sweep above proves the law and says nothing about whether the
    /// real windows land on the right side of it.
    #[test]
    fn the_default_window_draws_all_three_charts_and_the_floor_size_drops_exactly_one() {
        // Both budgets measured by instrumenting the real card: 316pt at 1440x920, and
        // 156pt at 1080x720 with the rail open after the log pane was made to yield to
        // the charts rather than the other way round. The row height is `mono(9.5)`'s,
        // the font the charts label their own axes in.
        let row = 12.53;

        let roomy = apportion_chart_heights(316.0, row);
        assert_eq!(roomy.drawn(), 3, "the default window lost a chart: {roomy:?}");

        // Three charts genuinely do not fit the floor size: their minimums plus gaps
        // come to about 167pt against a 156pt budget. Dropping one on purpose is the
        // designed outcome, and it is a different thing from the two silent
        // early-returns this replaced.
        let tight = apportion_chart_heights(156.0, row);
        assert_eq!(tight.drawn(), 2, "the floor size did not collapse as designed: {tight:?}");
        assert!(tight.advantage.is_none(), "the wrong chart was dropped: {tight:?}");
        let (min_main, min_latency, _) = minimum_chart_heights(row);
        assert!(tight.main >= min_main && tight.latency.unwrap() >= min_latency);
    }

    #[test]
    fn the_run_never_ends_and_the_log_buffers_never_grow_without_bound() {
        // The endless run is a hard requirement, so the thing that could break it is
        // the thing that gets tested: unbounded log growth.
        let mut s = state("attention");
        s.speed = 25.0;
        for _ in 0..4_000 {
            s.advance(1.0 / 60.0);
        }
        assert!(s.step > 5_000.0, "the run stalled at step {}", s.step);
        for log in &s.logs {
            assert!(
                log.len() <= LOG_CAPACITY,
                "a log pane grew to {} entries, past its {LOG_CAPACITY} cap",
                log.len()
            );
        }
    }

    #[test]
    fn a_paused_lane_does_not_advance() {
        let mut s = state("attention");
        s.playing = false;
        for _ in 0..600 {
            s.advance(1.0 / 60.0);
        }
        assert_eq!(s.step, 0.0);
    }

    #[test]
    fn restart_returns_every_piece_of_state_to_the_start() {
        let mut s = state("attention");
        for _ in 0..1_200 {
            s.advance(1.0 / 60.0);
        }
        assert!(s.step > 0.0 && s.logs[2].len() > 0);
        s.restart();
        assert_eq!(s.step, 0.0);
        assert_eq!(s.logged_to, 0);
        assert!(s.logs.iter().all(|l| l.is_empty()));
    }

    #[test]
    fn a_stalled_frame_does_not_jump_the_run_forward_by_minutes() {
        // A hidden window, a sleeping machine, or a slow first frame.
        let mut s = state("attention");
        s.advance(600.0);
        assert!(s.step < 200.0, "one stalled frame advanced the run to step {}", s.step);
    }

    #[test]
    fn every_planner_event_reaches_the_adaptive_pane_in_order() {
        let mut s = state("attention");
        s.speed = 25.0;
        // Run past the crossover so the whole event timeline has fired.
        while s.step < 900.0 {
            s.advance(1.0 / 60.0);
        }
        let milestones = s.logs[2].iter().filter(|e| e.kind == LineKind::Milestone).count();
        assert!(milestones >= 1, "no milestone lines reached the adaptive pane");
        // The pane holds trainer lines and narration together, and narration is
        // never routed to a stock column.
        for slot in [0usize, 1] {
            assert!(
                s.logs[slot].iter().all(|e| e.kind == LineKind::Routine),
                "planner narration leaked into a stock column"
            );
        }
    }

    #[test]
    fn the_forecast_readout_never_invents_a_crossover_that_does_not_exist() {
        for key in ["mlp1025", "chain", "cnn"] {
            let s = state(key);
            let (text, _) = forecast_readout(&s.model, 5_000.0);
            assert!(
                !text.contains("leads from"),
                "{key} promised a crossover it cannot reach: {text}"
            );
            assert!(text.contains("matched"), "{key} gave an unhelpful readout: {text}");
        }
        let s = state("attention");
        assert!(forecast_readout(&s.model, 10.0).0.contains("leads from step 673"));
        assert!(forecast_readout(&s.model, 5_000.0).0.contains("gap grows"));
    }

    #[test]
    fn no_visible_string_in_this_page_contains_an_em_dash() {
        let s = state("attention");
        let mut strings = vec![
            forecast_readout(&s.model, 10.0).0,
            forecast_readout(&s.model, 5_000.0).0,
        ];
        for arm in Arm::ALL {
            for step in [0.0, 100.0, 500.0, 5_000.0] {
                strings.push(column_description(&s.model, arm, step));
                strings.push(rate_caption(&s.model, arm, step));
            }
        }
        for text in strings {
            assert!(!text.contains('\u{2014}'), "em dash in {text:?}");
        }
    }

    #[test]
    fn the_leader_shown_matches_the_model_rather_than_being_tracked_separately() {
        let s = state("attention");
        let n = s.model.crossover_step_vs_best_stock().unwrap();
        assert_eq!(s.model.leader(n + 50.0), Arm::Blaze);
        assert_ne!(s.model.leader(100.0), Arm::Blaze);
    }
}
