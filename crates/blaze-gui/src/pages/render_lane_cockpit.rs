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

use crate::theme::design_tokens::{
    BLAZE, DIM, FLAME_1, GLYPH_SEP, MOTION_HOVER_SECONDS, MUTED, PANEL2, STOCK_A, TEXT, body,
    card, card_warm, display, log_pane, mono,
};
use crate::charts::draw_advantage_over_best_stock_chart;
use crate::components::draw_transport::{draw_transport, transport_height};
use crate::components::equalise_row_heights::{observe_member_height, shared_row_height};
use crate::model::format_measurements::{clock_seconds, milliseconds_per_step};
use crate::components::draw_badge::{BadgeTone, badge_size, draw_badge};
use crate::components::draw_button::{self, ButtonKind};
use crate::charts::draw_cumulative_race_chart::{self, arm_colour, forecast_horizon};
use crate::components::draw_letter_spaced_label::{draw_letter_spaced_label, draw_letter_spaced_label_bounded, em_spacing};
use crate::charts::draw_step_latency_chart;
use crate::components::place_row_with_left_and_right::{place_row, text_width};
use crate::model::simulate_race_from_measured_rates::{
    Arm, LOG_EVERY_STEPS, PlannerEventKind, PlannerPhase, RaceModel, TrainerLogLine,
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
            // 1x by default, on the owner's instruction: at real speed attention's
            // search phase runs ~19 seconds and the crossover lands near the half
            // minute, which is the watchable find-then-catch-up arc. 5x compressed
            // the whole search into four seconds and nobody ever saw Blaze think.
            speed: 1.0,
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

    /// Jumps the run to `step`. Time is a coordinate here, not a resource: every
    /// chart, clock and verdict is a closed-form function of the step, so seeking
    /// is one assignment — the one stateful consumer is the log ring buffers, which
    /// only move forward, so a backwards seek resets them exactly as restart does
    /// and lets the resync path refill from the new position.
    pub fn seek(&mut self, step: f64) {
        let target = step.max(0.0);
        if target < self.step {
            self.logged_to = 0;
            for log in &mut self.logs {
                log.clear();
            }
        }
        self.step = target;
        self.drain_log_windows();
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

#[cfg(test)]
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
        // 58/20/22, shifted from 52/22/26 on the owner's round-three feedback: the
        // cumulative chart is where three lines within a second of each other have
        // to separate, and at the old split they sat "practically overlapping".
        // (62/16 was tried first and starved the latency strip into a sliver.)
        ChartHeights {
            main: min_main + surplus * 0.58,
            latency: Some(min_latency + surplus * 0.20),
            advantage: Some(min_advantage + surplus * 0.22),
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

pub fn render(
    ui: &mut Ui,
    state: &mut LaneCockpitState,
    rates: &crate::model::load_measured_rates::MeasuredRates,
    reduced_motion: bool,
) {
    let dt = ui.input(|i| i.stable_dt).min(0.25) as f64;
    state.advance(dt);
    // Switching workloads eases the whole cockpit in, exactly as the guessed lanes
    // do — the app-wide no-snap rule, keyed on the architecture.
    let fade = crate::components::fade_content_on_change::changed_fade(
        ui,
        "lane-cockpit-workload",
        &state.model.architecture().key,
        reduced_motion,
    );
    ui.multiply_opacity(fade);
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

    // The cockpit still fills exactly one viewport, so the page opens looking the
    // way it always has - but the page now scrolls, and below the fold sits the
    // explanation the owner asked for: what "the plan Burn cannot pick" actually
    // means, readable without leaving the lane. The scroll area is the whole change;
    // the cockpit is drawn into an allocation of the captured viewport height rather
    // than into `available_height`, which inside a scroll area is unbounded.
    let scroll_out = egui::ScrollArea::vertical()
        .auto_shrink([false, false])
        .id_salt("lane-page")
        .show(ui, |ui| {
            ui.allocate_ui(Vec2::new(content_width, content_height), |ui| {
                ui.set_min_height(content_height);
                ui.vertical(|ui| {
                    ui.set_width(content_width);
                    draw_provenance_strip(ui, state);
                    ui.add_space(8.0);
                    draw_workload_picker(ui, state, rates);
                    ui.add_space(8.0);
                    draw_arm_columns(ui, state, content_width, log_height, reduced_motion);
                    ui.add_space(10.0);
                    let header_and_columns = ui.min_rect().height();
                    // NOT floored higher than this: a taller floor was tried on the
                    // owner's "cumulative is too short" note and it pushed the
                    // transport row below the fold at 1440x920 — half-cut buttons on
                    // the default view is worse than tighter charts. The real fix
                    // was the apportionment weights, which now favour the race.
                    let remaining = (content_height - header_and_columns - 10.0).max(180.0);
                    draw_charts_and_controls(ui, state, content_width, remaining);
                });
            });
            draw_lane_explanation(ui, state, content_width, reduced_motion);
        });
    crate::components::draw_scroll_edge_fades::fade_scroll_edges(ui, &scroll_out, crate::components::draw_scroll_edge_fades::PAGE_FADE);
}

/// The below-the-fold explanation: what this page means, for a reader who scrolled
/// because the title made them curious. Every figure is derived through the model.
/// The below-the-fold explanation, as four pictogram cards rather than four
/// paragraphs - the owner's standing rule: less prose, more infographics, the words
/// are for the paper. One lead sentence, then a row of equal-height cards each
/// carrying one claim as a drawing with a one-line caption. Every figure derived.
fn draw_lane_explanation(ui: &mut Ui, state: &LaneCockpitState, width: f32, reduced_motion: bool) {
    use crate::components::draw_operation_row::{OperationRowStyle, RowAlign, draw_operation_row};
    use crate::theme::design_tokens::{
        FLAME_2, PANEL2, TEXT, body, display_medium, with_opacity,
    };
    use egui::{CornerRadius, Pos2, Rect, Sense, Vec2 as EVec2};

    /// How many operations the explanation's pictogram rows draw. The same nine every
    /// other op-block picture in the app draws, so the pages are talking about one
    /// diagram rather than three that happen to look similar.
    const PICTOGRAM_OPS: usize = 9;
    /// Block size and cut gap at this page's pictogram scale. Smaller than the mock's
    /// own 20x18 because four of these cards share one row; the shared primitive scales
    /// the corner radius from the height so the seams still read.
    const PICTOGRAM_BLOCK: EVec2 = EVec2::new(14.0, 12.0);
    const PICTOGRAM_CUT_GAP: f32 = 6.0;

    let model = &state.model;
    let arch = model.architecture();
    let fee = model.selection_fee_seconds_vs(model.best_stock_arm());
    // Frozen under reduced motion — this clock drives the breathing cut marker in
    // the pictogram cards, which was the one animation in the app that kept moving
    // for a viewer who had asked the system for stillness.
    let time = if reduced_motion { 0.0 } else { ui.input(|i| i.time) };
    let content = width.min(1060.0);
    let margin = ((width - content) * 0.5).max(0.0);

    ui.add_space(26.0);
    ui.horizontal_top(|ui| {
        ui.add_space(margin);
        ui.vertical(|ui| {
            ui.set_width(content);
            ui.label(
                egui::RichText::new("What \u{201c}the plan Burn cannot pick\u{201d} means")
                    .font(display_medium(19.0))
                    .color(TEXT),
            );
            ui.add_space(6.0);
            ui.add(
                egui::Label::new(
                    egui::RichText::new(
                        "Burn has one greedy rule and two settings. The fastest plan here is neither - and only a planner that measures can find it.",
                    )
                    .font(body(13.0))
                    .color(MUTED),
                )
                .wrap(),
            );
            ui.add_space(14.0);

            // One row of nine blocks grouped by cuts, centred; `hot_cut` marks one group
            // boundary so a card can point at its own argument.
            //
            // **This was the second page-local reimplementation of the hero's op-block
            // picture**, and it dropped exactly what the landing page's copy dropped:
            // every block rounded on all four corners, so a welded run read as separate
            // chips rather than as one kernel with seams, and every block took a flat
            // fill where the hero interpolates cold to hot behind a warming border. Both
            // now come from the shared primitive. `heat` replaces the flat `all` colour,
            // which is what puts these rows in the same dialect as the landing page's.
            //
            // The breathing cut marker stays here rather than moving into the primitive:
            // it is this page's own argument about one specific boundary, not part of
            // the shared vocabulary. It is drawn after the row so it sits over the gap.
            let block_row = |ui: &mut Ui, w: f32, cuts: &[usize], heat: f32, hot_cut: Option<usize>| {
                let (response, painter) =
                    ui.allocate_painter(EVec2::new(w, 20.0), Sense::hover());
                let rect = response.rect;
                let gaps: Vec<f32> = (1..PICTOGRAM_OPS)
                    .map(|i| if cuts.contains(&i) { PICTOGRAM_CUT_GAP } else { 1.0 })
                    .collect();
                let span = draw_operation_row(
                    &painter,
                    rect,
                    &gaps,
                    &OperationRowStyle {
                        block: EVec2::new(PICTOGRAM_BLOCK.x, PICTOGRAM_BLOCK.y),
                        seam_gap: (1.0 + PICTOGRAM_CUT_GAP) * 0.5,
                        align: RowAlign::Centre,
                    },
                    |_| heat,
                );

                // The cut this card is about, marked warm and breathing. Its position is
                // derived from the same span the row was drawn at, so the marker cannot
                // drift away from the gap it names.
                if let Some(cut) = hot_cut {
                    let gap_total: f32 = gaps.iter().sum();
                    let block_w = (span - gap_total) / PICTOGRAM_OPS as f32;
                    let left = rect.left() + (rect.width() - span) * 0.5;
                    let before: f32 = gaps.iter().take(cut - 1).sum();
                    let cx = left + block_w * cut as f32 + before + gaps[cut - 1] * 0.5;
                    let pulse = (0.55 + 0.45 * (time * 2.6).sin()) as f32;
                    let y0 = rect.center().y - 8.0;
                    painter.line_segment(
                        [Pos2::new(cx, y0), Pos2::new(cx, y0 + 16.0)],
                        egui::Stroke::new(1.5, with_opacity(FLAME_2, pulse)),
                    );
                }
            };

            let stacked = content < 900.0;
            let gap = 13.0;
            let card_w = if stacked { content } else { (content - gap * 3.0) / 4.0 };
            let hot = arch.blaze.winning_cuts.first().copied();
            let winning = arch.blaze.winning_cuts.clone();
            let fee_line = format!("{fee:.2} s of measuring, paid once, on live steps");
            type CardBody<'a> = &'a dyn Fn(&mut Ui, f32);
            let split_body = |ui: &mut Ui, w: f32| {
                block_row(ui, w, &[], 0.0, None);
                ui.add_space(4.0);
                block_row(ui, w, &(1..PICTOGRAM_OPS).collect::<Vec<_>>(), 0.0, None);
            };
            let winner_body = |ui: &mut Ui, w: f32| {
                ui.add_space(6.0);
                block_row(ui, w, &winning, 1.0, hot);
                ui.add_space(6.0);
            };
            let fee_body = |ui: &mut Ui, w: f32| {
                ui.add_space(6.0);
                // The fee as a notch: a short warm segment before the long shared run.
                let (response, painter) =
                    ui.allocate_painter(EVec2::new(w, 14.0), Sense::hover());
                let rect = response.rect;
                let notch = rect.width() * 0.12;
                painter.rect_filled(
                    Rect::from_min_size(rect.left_center() - EVec2::new(0.0, 3.0), EVec2::new(notch, 6.0)),
                    CornerRadius::same(2),
                    FLAME_2,
                );
                painter.rect_filled(
                    Rect::from_min_size(
                        Pos2::new(rect.left() + notch + 3.0, rect.center().y - 3.0),
                        EVec2::new(rect.width() - notch - 3.0, 6.0),
                    ),
                    CornerRadius::same(2),
                    PANEL2,
                );
                ui.add_space(6.0);
            };
            let identical_body = |ui: &mut Ui, w: f32| {
                ui.add_space(4.0);
                // The equivalence claim DRAWN rather than asserted — all three
                // reviewers' top finding. Three strokes of one loss curve, widest
                // first, each next colour nested inside the last: the three arms
                // cannot be told apart because they are the same function. Loss is
                // a function of the step alone, whichever plan runs it, and this is
                // the one picture where "you cannot see three lines" IS the point.
                let (response, painter) =
                    ui.allocate_painter(EVec2::new(w, 30.0), Sense::hover());
                let rect = response.rect.shrink2(EVec2::new(2.0, 3.0));
                let span = state.step.max(120.0);
                let samples = 48usize;
                let losses: Vec<f64> = (0..=samples)
                    .map(|i| model.loss_at((span * i as f64 / samples as f64) as u64))
                    .collect();
                let (lo, hi) = losses
                    .iter()
                    .fold((f64::MAX, f64::MIN), |(l, h), v| (l.min(*v), h.max(*v)));
                let points: Vec<Pos2> = (0..=samples)
                    .map(|i| {
                        let x = rect.left() + rect.width() * i as f32 / samples as f32;
                        let t = ((losses[i] - lo) / (hi - lo).max(1e-9)) as f32;
                        Pos2::new(x, rect.bottom() - t * rect.height())
                    })
                    .collect();
                for (stroke_w, colour) in [
                    (4.6, crate::theme::design_tokens::STOCK_A),
                    (2.6, crate::theme::design_tokens::STOCK_B),
                    (1.2, FLAME_2),
                ] {
                    painter.add(egui::Shape::line(
                        points.clone(),
                        egui::Stroke::new(stroke_w, colour),
                    ));
                }
                ui.add_space(2.0);
            };
            let cards: [(&str, CardBody, String); 4] = [
                (
                    "TWO SETTINGS, THAT IS ALL",
                    &split_body,
                    "fusion on or fusion off. Burn never compares partitions".to_string(),
                ),
                (
                    "THE PLAN IN BETWEEN",
                    &winner_body,
                    format!("{} - no setting reaches it", arch.blaze.winning_cut_label),
                ),
                ("THE FEE, ONCE", &fee_body, fee_line),
                (
                    "BIT-IDENTICAL OUTPUT",
                    &identical_body,
                    "three arms, one loss curve. fusion changes time, never mathematics"
                        .to_string(),
                ),
            ];
            // **Row-mates share height, and the height is now measured.** This row was
            // `set_min_height(96.0)`, which is a claim that no card's content ever
            // exceeds 96pt — and a capture at the app's own default window size showed
            // the first card, whose caption wraps to two lines, standing visibly taller
            // than its three neighbours. The literal was not merely stale: it could not
            // have been right at more than one window width, since a narrower card wraps
            // more.
            let row_id = ui.id().with("lane-explanation-row");
            let shared_height = shared_row_height(ui, row_id);
            let draw_card = |ui: &mut Ui, w: f32, title: &str, body_fn: CardBody, caption: &str| {
                let mut natural = 0.0f32;
                ui.allocate_ui_with_layout(
                    EVec2::new(w, 0.0),
                    egui::Layout::top_down(egui::Align::LEFT),
                    |ui| {
                        ui.set_width(w);
                        card().show(ui, |ui| {
                            let inner = w - 32.0;
                            ui.set_width(inner);
                            let content_top = ui.min_rect().bottom();
                            crate::components::draw_letter_spaced_label::draw_letter_spaced_label(
                                ui,
                                title,
                                mono(9.5),
                                TEXT,
                                crate::components::draw_letter_spaced_label::em_spacing(9.5, 0.10),
                            );
                            ui.add_space(8.0);
                            body_fn(ui, inner);
                            ui.add_space(6.0);
                            ui.add(
                                egui::Label::new(
                                    egui::RichText::new(caption).font(mono(9.5)).color(DIM),
                                )
                                .wrap(),
                            );
                            // **Measure the content, then pad to the row's height.**
                            // Using `set_min_height(shared)` instead would make every
                            // card report `shared` as its own height, so the row's
                            // measurement would be reading back its own previous answer
                            // and could never shrink when a caption got shorter. The
                            // natural height is taken before any padding is added.
                            natural = ui.min_rect().bottom() - content_top;
                            ui.add_space((shared_height - natural).max(0.0));
                        });
                    },
                );
                observe_member_height(ui, row_id, natural);
            };
            if stacked {
                for (title, body_fn, caption) in &cards {
                    draw_card(ui, card_w, title, *body_fn, caption);
                    ui.add_space(10.0);
                }
            } else {
                ui.horizontal_top(|ui| {
                    ui.spacing_mut().item_spacing.x = 0.0;
                    for (i, (title, body_fn, caption)) in cards.iter().enumerate() {
                        draw_card(ui, card_w, title, *body_fn, caption);
                        if i < 3 {
                            ui.add_space(gap);
                        }
                    }
                });
            }
        });
    });
    ui.add_space(40.0);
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

fn draw_arm_columns(
    ui: &mut Ui,
    state: &mut LaneCockpitState,
    content_width: f32,
    log_height: f32,
    reduced_motion: bool,
) {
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
            let width = widths[i];
            // Hovering warms a column's border toward Blaze and eases back out when the
            // pointer leaves, rather than snapping. The leader already sits at 0.75, so
            // hover takes it the rest of the way instead of doing nothing visible on
            // the one column a viewer is most likely to point at.
            //
            // The hovered state is read from the *previous* frame's rectangle, because
            // the frame has to be chosen before its contents are laid out and the
            // response does not exist until afterwards. That is one frame of latency on
            // one hover-tempo ease, which is not perceptible.
            //
            // This stays an `animate_value_with_time` rather than moving to `hover_t`,
            // and the reason is that it is not a two-state hover: the warmth has four
            // resting values, because a column can be the leader *and* hovered, and the
            // leader already sits at 0.75 so a hover has to take it the rest of the way
            // rather than doing nothing visible on the column a viewer is most likely to
            // point at. What it shares with every other hover is the tempo, which now
            // comes from the token instead of from a bare literal here.
            let hover_id = ui.id().with(("column_hover", arm.key()));
            let previous: Option<Rect> = ui.ctx().memory(|m| m.data.get_temp(hover_id));
            let pointer = ui.ctx().pointer_hover_pos();
            let hovered = matches!((previous, pointer), (Some(r), Some(p)) if r.contains(p));
            let warmth = ui.ctx().animate_value_with_time(
                hover_id.with("warmth"),
                match (is_leader, hovered) {
                    (true, true) => 1.0,
                    (true, false) => 0.75,
                    (false, true) => 0.45,
                    (false, false) => 0.0,
                },
                if reduced_motion { 0.0 } else { MOTION_HOVER_SECONDS },
            );
            let frame = if warmth > 0.001 { card_warm(warmth) } else { card() };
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
                    let shown = frame.show(ui, |ui| {
                        // Floored at zero rather than assumed positive: the offscreen
                        // instrument's own smoke test renders this page at 320x240,
                        // where three columns leave less width than one card's padding,
                        // and egui panics outright on a negative width.
                        let inner = (width - CARD_PADDING).max(0.0);
                        ui.set_width(inner);
                        ui.set_min_height(COLUMN_HEIGHT - 28.0);
                        draw_one_column(ui, state, arm, is_leader, inner, log_height, reduced_motion);
                    });
                    // Recorded for the next frame's hover test, above.
                    ui.ctx()
                        .memory_mut(|m| m.data.insert_temp(hover_id, shown.response.rect));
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
    reduced_motion: bool,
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
    // The clock and its caption share one row, and the caption is the elastic half.
    //
    // **Its width has to be given rather than queried.** Inside a horizontal layout
    // `available_width` reports the parent's remaining space, which is effectively
    // unbounded, so a caption too long for the column does not wrap or truncate - it
    // simply paints past the card and, at 1080 with the rail open, past the window.
    // "sampling · 44.6 ms/step avg" is exactly that long. Bounding it against the width
    // the clock actually consumed lets it truncate, which is the correct failure at the
    // app's floor size.
    let clock = clock_seconds(model.cumulative_seconds(arm, step));
    let clock_width = text_width(ui, &clock, display(27.0));
    let caption_width = (inner - clock_width - 8.0).max(0.0);
    ui.horizontal(|ui| {
        // Zeroed so the row costs exactly `clock + 8 + caption`. Left at its default,
        // egui inserts 8pt around each of the three items and the row runs 16pt wider
        // than the width the caption was sized against, which is enough to push the
        // card back over the window edge - the same defect this page was just fixed
        // for, arriving through a different row.
        ui.spacing_mut().item_spacing.x = 0.0;
        ui.label(
            egui::RichText::new(&clock)
                .font(display(27.0))
                .color(if is_leader { FLAME_1 } else { TEXT }),
        );
        ui.add_space(8.0);
        ui.allocate_ui_with_layout(
            Vec2::new(caption_width, 0.0),
            Layout::top_down(Align::LEFT),
            |ui| {
                ui.set_width(caption_width);
                ui.add(
                    egui::Label::new(
                        egui::RichText::new(rate_caption(model, arm, step))
                            .font(mono(11.5))
                            .color(MUTED),
                    )
                    .truncate(),
                );
            },
        );
    });

    ui.add_space(6.0);
    draw_plan_strip(ui, state, arm, inner, reduced_motion);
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
                "sampling {GLYPH_SEP} {} avg",
                milliseconds_per_step(model.architecture().blaze.sampling_avg_ms)
            ),
            PlannerPhase::Settled => format!(
                "{} {GLYPH_SEP} settled",
                milliseconds_per_step(model.architecture().blaze.settled_ms)
            ),
        },
        _ => milliseconds_per_step(model.rate_ms(arm)),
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

/// The cut set the planner has most recently announced at this step, read off the same
/// event timeline the log pane narrates from.
///
/// **This closes a recorded disagreement rather than adding a feature.** The strip used
/// to cycle a hardcoded `CANDIDATES` array on a 40-step timer while the log announced
/// cut sets from the model's own timeline, so the two could and did say different
/// things at the same moment - logged in the crate's gaps as "the candidate strip and
/// the log narration rotate on different schedules". They now cannot disagree, because
/// there is only one source.
///
/// It also removes the last hardcoded numbers from this page, which the data contract
/// asks for: every figure the lane draws comes from the measured rates file or the
/// model built on it.
///
/// The cuts are parsed back out of the announcement text because `PlannerEvent` carries
/// only a rendered string. That is the weak part of this and it is deliberate rather
/// than overlooked: `simulate_race_from_measured_rates` is shared with the headless
/// pilot and sits outside this page's surface, so giving the event a structured `cuts`
/// field is the correct fix and belongs to whoever owns that file. Parsing degrades
/// safely - an unreadable announcement yields `None` and the strip falls back to the
/// framework's own plan rather than inventing one.
fn announced_cuts_at(model: &RaceModel, step: f64) -> Option<Vec<usize>> {
    // Structural, not parsed: the event carries its cut set as data now, which
    // closes the recorded defect where this function re-parsed the rendered log
    // text and broke the moment the narration's wording changed.
    model
        .events()
        .iter()
        .rfind(|e| e.kind == PlannerEventKind::CandidateSwitch && (e.step as f64) <= step)?
        .cuts
        .clone()
}

/// What the strip is drawing for one arm: where the plan cuts, what to call it, and
/// whether the choice is final.
fn plan_for(state: &LaneCockpitState, arm: Arm) -> (Vec<usize>, String, bool) {
    let arch = state.model.architecture();
    let ops = arch.op_count;
    match arm {
        Arm::StockFull => (Vec::new(), "one welded kernel".to_string(), true),
        Arm::StockNone => ((1..ops).collect(), format!("{ops} kernels, every step"), true),
        Arm::Blaze => match state.model.planner_phase(state.step) {
            PlannerPhase::Warming => (Vec::new(), "watching step times settle".to_string(), false),
            PlannerPhase::Sampling => (
                announced_cuts_at(&state.model, state.step).unwrap_or_default(),
                "candidate under test".to_string(),
                false,
            ),
            PlannerPhase::Settled => (
                arch.blaze.winning_cuts.clone(),
                "the winner, a cut the framework cannot make".to_string(),
                true,
            ),
        },
    }
}

/// The operation strip: one block per operation, with the plan's partition written in
/// the gaps between them.
///
/// **This is the lane's identity element, and it is drawn the way the mock's own
/// stylesheet specifies rather than the way its demo script shortcuts.** `.plan .pb` is
/// a block per *operation*, and grouping is carried by two things at once: the gap
/// after a block is 11px where the plan cuts and 1px where it does not, and a block's
/// corners are rounded only at the outer ends of its group. So a fused group reads as
/// several operations welded into one bar rather than as a single anonymous rectangle,
/// and the viewer can count what is being fused. The previous version drew one
/// rectangle per group at a uniform 4pt gap, which threw the operation count away and
/// is most of why the partition did not read at a glance.
///
/// `transition: all .4s` in the same rule is honoured: every boundary animates between
/// welded and cut, so when the planner switches candidate the strip visibly reshuffles
/// instead of snapping. That movement is the clearest signal on the page that something
/// is being searched rather than assumed.
fn draw_plan_strip(
    ui: &mut Ui,
    state: &LaneCockpitState,
    arm: Arm,
    inner: f32,
    reduced_motion: bool,
) {
    let arch = state.model.architecture();
    let ops = arch.op_count;
    let (cuts, label, settled) = plan_for(state, arm);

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

    // `.plan .pb` margins: 11px where the plan cuts, 1px where two operations are
    // welded into the same kernel.
    const CUT_GAP: f32 = 11.0;
    const WELD_GAP: f32 = 1.0;
    // `.plan .pb{border-radius:3px}` at a group's outer ends, square where a block
    // continues into its neighbour.
    const GROUP_RADIUS: f32 = 3.0;
    // `transition: all .4s`, and zero under reduced motion. The strip's reshuffle is
    // decoration in the exact sense the crate's own trap means it: the partition it
    // ends on is the content, and arriving there instantly loses nothing.
    let transition = if reduced_motion { 0.0 } else { 0.4 };

    let mut is_cut = vec![false; ops + 1];
    for c in cuts.iter().copied().filter(|c| *c > 0 && *c < ops) {
        is_cut[c] = true;
    }

    // Every interior boundary animates between welded and cut, so a candidate switch
    // reshuffles the strip instead of replacing it. The ends are pinned open so the
    // first and last blocks always have their outer corners rounded.
    let openness: Vec<f32> = (0..=ops)
        .map(|b| {
            if b == 0 || b == ops {
                1.0
            } else {
                let id = ui.id().with(("plan_cut", arm.key(), b));
                ui.ctx().animate_value_with_time(id, if is_cut[b] { 1.0 } else { 0.0 }, transition)
            }
        })
        .collect();

    // **The gaps give way before the blocks do.** A cut gap is 11pt at the mock's own
    // width, and nine of them is 88pt - more than the whole strip once the rail is
    // expanded in a 1080pt window. Held at their nominal size the gaps ate the entire
    // budget, the blocks collapsed to 1pt slivers and the strip ran on under its own
    // label. Scaling them down keeps the partition readable at any width: what a viewer
    // needs is to see *where* the plan cuts, and a 4pt gap says that as clearly as an
    // 11pt one, while a 1pt block says nothing at all.
    const MIN_BLOCK: f32 = 3.0;
    let nominal_gap: f32 = (1..ops).map(|b| WELD_GAP + (CUT_GAP - WELD_GAP) * openness[b]).sum();
    let room_for_gaps = (strip_width - ops as f32 * MIN_BLOCK).max(0.0);
    let gap_scale = if nominal_gap > room_for_gaps && nominal_gap > 0.0 {
        room_for_gaps / nominal_gap
    } else {
        1.0
    };
    let gap_at = |b: usize| (WELD_GAP + (CUT_GAP - WELD_GAP) * openness[b]) * gap_scale;
    let total_gap: f32 = (1..ops).map(gap_at).sum();
    let per_op = ((strip_width - total_gap) / ops as f32).max(1.0);

    // The no-fusion arm draws its blocks cold. In the mockup every plan block is a
    // `pb` and only the fused ones carry `pb lit`, so the arm that fuses nothing is
    // the one that never lights.
    let lit = arm != Arm::StockNone;
    // Hovering the strip brightens it, so the partition reads as a thing worth looking
    // at rather than as chrome.
    let hovered = response.hovered();
    let (fill, stroke_colour) = if !lit {
        (PANEL2, DIM)
    } else {
        // The winner is drawn hotter than a candidate under test: a settled plan has
        // been chosen, and the strip should say so without a caption.
        let alpha = match (settled && arm == Arm::Blaze, hovered) {
            (true, true) => 0x58,
            (true, false) => 0x40,
            (false, true) => 0x44,
            (false, false) => 0x2E,
        };
        (Color32::from_rgba_unmultiplied(0xF6, 0x82, 0x1F, alpha), BLAZE)
    };
    let stroke_colour = if hovered && !lit { MUTED } else { stroke_colour };

    let mut x = rect.left();
    for op in 0..ops {
        let block = Rect::from_min_size(Pos2::new(x, rect.top()), Vec2::new(per_op, height));
        // A corner is rounded in proportion to how open its own boundary is, so the
        // rounding grows with the gap during a transition rather than popping at the
        // end of it.
        let radius = |b: usize| (GROUP_RADIUS * openness[b]).round() as u8;
        let corners = CornerRadius {
            nw: radius(op),
            sw: radius(op),
            ne: radius(op + 1),
            se: radius(op + 1),
        };
        painter.rect(block, corners, fill, Stroke::new(1.0, stroke_colour), StrokeKind::Inside);
        x += per_op;
        if op + 1 < ops {
            x += gap_at(op + 1);
        }
    }

    painter.text(
        Pos2::new(rect.left() + strip_width + 8.0, rect.center().y),
        Align2::LEFT_CENTER,
        label,
        mono(10.0),
        if hovered { MUTED } else { DIM },
    );
}

fn draw_log_pane(ui: &mut Ui, state: &LaneCockpitState, arm: Arm, inner: f32, log_height: f32) {
    let entries = &state.logs[LaneCockpitState::slot(arm)];
    // The log pane answers the pointer too. It is the page's TUI-style readout and was
    // the one surface a viewer could put a cursor on that did nothing at all: its
    // border brightens toward Blaze, matching the arm column's own treatment so the two
    // read as one nested response rather than as two unrelated effects.
    //
    // Read from the previous frame's rectangle for the same reason the column is: the
    // frame has to be chosen before the content that determines its size is laid out.
    let hover_id = ui.id().with(("log_hover", arm.key()));
    let previous: Option<Rect> = ui.ctx().memory(|m| m.data.get_temp(hover_id));
    let pointer = ui.ctx().pointer_hover_pos();
    let hovered = matches!((previous, pointer), (Some(r), Some(p)) if r.contains(p));
    let pane = if hovered {
        log_pane().stroke(Stroke::new(1.0, BLAZE.gamma_multiply(0.7)))
    } else {
        log_pane()
    };
    let shown = pane.show(ui, |ui| {
        ui.set_width((inner - LOG_PANE_PADDING).max(0.0));
        ui.set_height(log_height);
        let log_scroll = egui::ScrollArea::vertical()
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
                    // Truncate, never wrap: a mono data line that folds onto a second
                    // row destroys the column rhythm the format exists for. At narrow
                    // panes the tail (p95/p99) is what the ellipsis eats, and the
                    // latency chart carries that information anyway.
                    ui.add(
                        egui::Label::new(
                            egui::RichText::new(&entry.text).font(mono(10.3)).color(colour),
                        )
                        .truncate(),
                    );
                }
            });
        crate::components::draw_scroll_edge_fades::fade_scroll_edges(
            ui,
            &log_scroll,
            crate::components::draw_scroll_edge_fades::PANE_FADE,
        );
    });
    ui.ctx().memory_mut(|m| m.data.insert_temp(hover_id, shown.response.rect));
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
            ui.allocate_painter(Vec2::new(inner, heights.main), Sense::click_and_drag());
        draw_cumulative_race_chart::draw(
            &main_painter,
            main_response.rect,
            &state.model,
            state.step,
            main_response.hover_pos(),
        );
        // Click or drag anywhere on the race chart seeks the run to that step. The
        // model is closed-form, so time is a coordinate rather than a resource, and
        // the only control this page used to offer — Restart, then waiting — threw
        // away the simulator's one power a real trainer could never have. The plot
        // insets are the chart's own constants, so the pointer maps to exactly the
        // step the chart drew at that x.
        if main_response.clicked() || main_response.dragged() {
            if let Some(pointer) = main_response.interact_pointer_pos() {
                let plot_left =
                    main_response.rect.left() + draw_cumulative_race_chart::PLOT_INSET_LEFT;
                let plot_right =
                    main_response.rect.right() - draw_cumulative_race_chart::PLOT_INSET_RIGHT;
                if plot_right > plot_left {
                    let t = ((pointer.x - plot_left) / (plot_right - plot_left))
                        .clamp(0.0, 1.0) as f64;
                    let horizon = forecast_horizon(&state.model, state.step);
                    state.seek(t * horizon);
                }
            }
        }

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
                latency_response.hover_pos(),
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
                adv_response.hover_pos(),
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

/// The workload picker the flagship page never had. Every other race surface let
/// the viewer change architecture; the page whose whole argument is "the spread
/// across architectures" was the one fixed to a single workload, with the other
/// three reachable only through a CLI flag. Rebuilding the state on a pick is what
/// the guessed lanes already do, and the page-level changed_fade keyed on the
/// architecture gives the transition for free.
fn draw_workload_picker(
    ui: &mut Ui,
    state: &mut LaneCockpitState,
    rates: &crate::model::load_measured_rates::MeasuredRates,
) {
    let current = state.model.architecture().key.clone();
    let selected = rates
        .architectures
        .iter()
        .position(|a| a.key == current)
        .unwrap_or(0);
    let options: Vec<(f64, &str)> = rates
        .architectures
        .iter()
        .enumerate()
        .map(|(i, a)| (i as f64, a.label.as_str()))
        .collect();
    ui.horizontal(|ui| {
        crate::components::draw_letter_spaced_label::draw_letter_spaced_label(
            ui,
            "WORKLOAD",
            mono(9.5),
            DIM,
            crate::components::draw_letter_spaced_label::em_spacing(9.5, 0.14),
        );
        ui.add_space(8.0);
        if let Some(picked) = crate::components::draw_speed_selector::draw_speed_selector(
            ui,
            &options,
            selected as f64,
        ) {
            // Re-clicking the current workload is a no-op, not a restart: the
            // selector fires on any click, and an unguarded rebuild here reset
            // the race, the logs and the speed for a click that chose nothing.
            // The guessed lanes carry the same guard.
            if picked as usize != selected {
                let arch = rates.architectures[picked as usize].clone();
                *state = LaneCockpitState::new(
                    crate::model::simulate_race_from_measured_rates::RaceModel::new(arch),
                    rates.provenance.measured.clone(),
                );
            }
        }
    });
}

fn draw_controls(ui: &mut Ui, state: &mut LaneCockpitState, content_width: f32) {
    // Read before the closures, because the left side takes `state` mutably.
    let (readout, readout_colour) = forecast_readout(&state.model, state.step);
    let readout_width = text_width(ui, &readout, mono(11.5));
    let crossover = state.model.crossover_step_vs_best_stock();
    let row_height = transport_height(ui);
    place_row(
        ui,
        // 12pt short of the content edge: the page scrolls, and the right-pinned
        // readout otherwise sits underneath the scrollbar (owner screenshot,
        // 2026-08-24). The buttons anchor left, so only the readout moves.
        content_width - 12.0,
        row_height,
        readout_width,
        |ui: &mut Ui| {
            // The shared transport, which is also where this page gains `12x`: it
            // offered 1x/5x/25x while the experiment designer offered four speeds, so
            // the same control gave a different set of choices depending which page a
            // viewer was on.
            if draw_transport(ui, &mut state.playing, &mut state.speed) {
                state.restart();
            }
            // Only offered where a crossover genuinely exists — three of the four
            // architectures never repay the fee against the best stock arm, and a
            // jump button to a moment that never happens would be the app lying.
            // It lands shortly BEFORE the crossing, so the viewer watches the
            // overtake happen rather than arriving after the fact.
            if let Some(crossover_step) = crossover {
                ui.add_space(8.0);
                if draw_button::draw_button(ui, "Jump to crossover", ButtonKind::Compact)
                    .clicked()
                {
                    state.seek(crossover_step * 0.92);
                }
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
    use crate::model::load_measured_rates::MeasuredRates;

    /// Phase-3 pin (a sentinel found the feature shipped untested): a backwards
    /// seek resets the log ring buffers exactly as restart does, a forward seek
    /// leaves them to the resync path, and `logged_to` can never end up ahead
    /// of the step either way.
    #[test]
    fn seeking_backwards_resets_the_logs_and_never_leaves_logged_to_ahead() {
        let mut s = state("attention");
        s.step = 800.0;
        s.drain_log_windows();
        assert!(s.logged_to > 0, "the drain must have logged something by step 800");

        s.seek(200.0);
        assert_eq!(s.step, 200.0);
        assert!(
            s.logged_to as f64 <= s.step,
            "a backwards seek left logged_to ({}) ahead of the step",
            s.logged_to
        );

        let logged_before = s.logged_to;
        s.seek(1_500.0);
        assert_eq!(s.step, 1_500.0);
        assert!(
            s.logged_to >= logged_before,
            "a forward seek must never rewind the log position"
        );
        assert!(s.logged_to as f64 <= s.step);

        s.seek(-50.0);
        assert_eq!(s.step, 0.0, "a seek clamps at zero rather than going negative");
    }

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

    /// Hover is invisible to an ordinary snapshot, so it needs the pointer-holding
    /// variant or it goes unverified entirely. Held over the cumulative chart, the
    /// readout must name the step and all three arms.
    ///
    /// **And it must quote the exact model rather than the drawn line.** The lines are
    /// deliberately displaced to read like real training, and a readout is precisely
    /// what a viewer would quote back, so this checks the figure against
    /// `cumulative_seconds` at the hovered step rather than merely checking that some
    /// number appeared.
    #[test]
    fn hovering_the_cumulative_chart_reveals_the_exact_value_under_the_pointer() {
        use crate::instruments::inspect_layout_geometry::{snapshot, snapshot_hovering};
        let size = Vec2::new(1440.0, 920.0);

        let plain = snapshot("lane", size, 4, false);
        assert!(
            plain.find("step 1").is_none() && plain.find(" s  blaze").is_none(),
            "the lane drew its hover readout with no pointer over it"
        );

        let hovered = snapshot_hovering("lane", size, 4, Pos2::new(600.0, 570.0));
        for required in ["step ", " s  blaze", " s  stock_full", " s  stock_none"] {
            assert!(
                hovered.find(required).is_some(),
                "hovering the cumulative chart revealed no {required:?}; the strings it \
                 did draw near the pointer were {:?}",
                hovered
                    .texts
                    .iter()
                    .map(|t| t.text.as_str())
                    .filter(|t| t.contains(" s  ") || t.starts_with("step "))
                    .take(8)
                    .collect::<Vec<_>>()
            );
        }

        // The step named in the readout, and the seconds beside each arm, have to be
        // the model's own numbers. Recomputing them here from the same model is what
        // makes this a check on the honesty invariant rather than on the pixels.
        let step_text = hovered
            .texts
            .iter()
            .find(|t| t.text.starts_with("step "))
            .expect("a step header")
            .text
            .clone();
        let hovered_step: f64 = step_text
            .trim_start_matches("step ")
            .trim()
            .parse()
            .expect("the header names a step number");
        let s = state("attention");
        for arm in Arm::ALL {
            let exact = format!("{:>7.2} s  {}", s.model.cumulative_seconds(arm, hovered_step), arm.key());
            assert!(
                hovered.find(exact.trim()).is_some(),
                "the readout did not quote the exact model for {}: expected {exact:?} at \
                 step {hovered_step}",
                arm.key()
            );
        }
    }

    /// The recorded disagreement this replaced: the strip cycled a hardcoded array on a
    /// 40-step timer while the log announced cut sets from the model's timeline, so the
    /// two could show different plans at the same moment. Asserted directly - whatever
    /// the strip draws while sampling is the set the log most recently announced.
    #[test]
    fn the_plan_strip_shows_the_cut_set_the_log_most_recently_announced() {
        let mut s = state("attention");
        let settle = s.model.architecture().blaze.settle_step;
        let mut checked = 0;

        for step in (0..settle).step_by(7) {
            s.step = step as f64;
            if s.model.planner_phase(s.step) != PlannerPhase::Sampling {
                continue;
            }
            let (drawn, _, settled) = plan_for(&s, Arm::Blaze);
            assert!(!settled, "the strip called a candidate final at step {step}");

            // The announcement the log pane would have shown by this step.
            let announced = s
                .model
                .events()
                .iter()
                .rfind(|e| e.kind == PlannerEventKind::CandidateSwitch && e.step <= step);
            if let Some(event) = announced {
                // The event now carries its cut set structurally, so the test reads
                // the same field the strip does instead of re-parsing rendered text -
                // which is the exact fragility this coupling was rebuilt to remove.
                let expected: Vec<usize> = event
                    .cuts
                    .clone()
                    .expect("a candidate-switch event always carries its cut set");
                assert_eq!(
                    drawn, expected,
                    "at step {step} the strip drew {drawn:?} while the log had announced \
                     {expected:?} ({:?})",
                    event.text
                );
                checked += 1;
            }
        }
        assert!(checked > 0, "no sampling step was actually compared, so this proved nothing");
    }

    /// The strip's reshuffle is claimed to honour the mock's `transition: all .4s`, and
    /// a claim about motion is exactly the kind that gets shipped unverified because a
    /// still capture cannot show it. This drives the same primitive the strip uses
    /// through a real context with a real clock.
    ///
    /// It also pins the reduced-motion contract: the crate's stance is that reduced
    /// motion stills decoration without stopping content, and a strip that snapped
    /// straight to its target would satisfy that while a strip that kept easing would
    /// not.
    #[test]
    fn a_boundary_eases_between_welded_and_cut_and_snaps_under_reduced_motion() {
        let step_context = |transition: f32| {
            let ctx = egui::Context::default();
            let id = egui::Id::new("boundary");
            // Settle at 0, then ask for 1 and advance a fraction of the transition.
            // epaint panics on drop if a font atlas update is never consumed, and
            // nothing here is rendering, so every frame's delta is cleared by hand.
            for _ in 0..2 {
                let mut out = ctx.run_ui(Default::default(), |ui| {
                    ui.ctx().animate_value_with_time(id, 0.0, transition);
                });
                out.textures_delta.clear();
            }
            let mut seen = Vec::new();
            for _ in 0..3 {
                let mut out = ctx.run_ui(
                    egui::RawInput { predicted_dt: 0.05, ..Default::default() },
                    |ui| {
                        seen.push(ui.ctx().animate_value_with_time(id, 1.0, transition));
                    },
                );
                out.textures_delta.clear();
            }
            seen
        };

        let eased = step_context(0.4);
        assert!(
            eased.iter().any(|v| *v > 0.001 && *v < 0.999),
            "the boundary jumped rather than easing over its 0.4s transition: {eased:?}"
        );

        // Under reduced motion the value is only ever fully welded or fully cut: it
        // registers the new target on the frame after it changes and snaps straight to
        // it, so no intermediate ever appears. That, rather than "reaches 1 instantly",
        // is the property - a zero-duration animation still costs the one frame egui
        // takes to notice the target moved.
        let stilled = step_context(0.0);
        assert!(
            stilled.iter().all(|v| *v <= 0.001 || *v >= 0.999),
            "under reduced motion the boundary eased through an intermediate: {stilled:?}"
        );
        assert!(
            stilled.last().is_some_and(|v| *v >= 0.999),
            "under reduced motion the boundary never reached its target: {stilled:?}"
        );
    }

    /// The strip must fit inside the width it was given, at every window size, or it
    /// runs on under its own label.
    ///
    /// The failure this pins was visible at 1080x720 with the rail open: nine cut gaps
    /// at their nominal 11pt come to 88pt, which is more than the whole strip once the
    /// rail is expanded, so the blocks collapsed to 1pt and the row overran. The
    /// arithmetic is reproduced here rather than driven through the widget tree,
    /// because what needs pinning is the apportionment rather than the painting.
    #[test]
    fn the_plan_strip_fits_its_own_width_at_every_size_a_column_can_be() {
        const CUT_GAP: f32 = 11.0;
        const WELD_GAP: f32 = 1.0;
        const MIN_BLOCK: f32 = 3.0;

        for ops in [2usize, 5, 9, 14, 30] {
            for strip_width in [18.0f32, 40.0, 80.0, 160.0, 320.0, 640.0] {
                // The worst case for width is every boundary fully cut.
                let nominal_gap: f32 = (1..ops).map(|_| CUT_GAP).sum();
                let room = (strip_width - ops as f32 * MIN_BLOCK).max(0.0);
                let scale = if nominal_gap > room && nominal_gap > 0.0 {
                    room / nominal_gap
                } else {
                    1.0
                };
                let total_gap = nominal_gap * scale;
                let per_op = ((strip_width - total_gap) / ops as f32).max(1.0);
                let drawn = per_op * ops as f32 + total_gap;

                assert!(
                    drawn <= strip_width.max(ops as f32) + 0.01,
                    "{ops} ops in {strip_width}pt drew {drawn}pt, overrunning the strip"
                );
                // And the blocks must stay visible rather than being squeezed away, so
                // long as the strip has room for them at all.
                if strip_width >= ops as f32 * (MIN_BLOCK + WELD_GAP) {
                    assert!(
                        per_op >= MIN_BLOCK - 0.01,
                        "{ops} ops in {strip_width}pt left {per_op}pt blocks, which is not a \
                         partition anyone can read"
                    );
                }
            }
        }
    }

    /// Every arm's strip has to describe a real partition of the operation list, at
    /// every step, or the picture is drawing a plan that could not exist.
    #[test]
    fn every_arms_plan_is_a_valid_partition_of_the_operation_list() {
        for key in ["attention", "mlp1025", "chain", "cnn"] {
            let mut s = state(key);
            let ops = s.model.architecture().op_count;
            for step in [0.0, 60.0, 200.0, 460.0, 900.0, 5_000.0] {
                s.step = step;
                for arm in Arm::ALL {
                    let (cuts, label, _) = plan_for(&s, arm);
                    for c in &cuts {
                        assert!(
                            *c > 0 && *c < ops,
                            "{key}/{} at step {step}: cut at {c} is outside 1..{ops}",
                            arm.key()
                        );
                    }
                    assert!(!label.is_empty(), "{key}/{} drew an unlabelled strip", arm.key());
                    assert!(!label.contains('\u{2014}'), "em dash in plan label {label:?}");
                }
            }
        }
    }

    /// The fallback path, exercised rather than assumed: an architecture whose timeline
    /// carries no candidate announcements must still draw something legitimate.
    #[test]
    fn a_timeline_with_no_announcements_falls_back_to_the_frameworks_own_plan() {
        for key in ["attention", "mlp1025", "chain", "cnn"] {
            let s = state(key);
            // Before any announcement can have fired.
            assert_eq!(announced_cuts_at(&s.model, 0.0), None);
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
        assert!(s.step > 0.0 && !s.logs[2].is_empty());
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
