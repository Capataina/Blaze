//! The two-column race the guessed-a-setting lanes are both built from.
//!
//! The headline lane races three arms because its point is that neither stock setting
//! reaches the winner. These two lanes race **two**, because their point is narrower
//! and sharper: a user of stock Burn has one switch with two positions, they picked
//! one of them, and this is what that pick cost. Showing the position they did not
//! pick would answer a question they are not being asked.
//!
//! One module renders both lanes because they are the same view with the reference
//! arm swapped and the copy derived from the outcome. Keeping them as one view is
//! what guarantees the pair reads as two positions of one switch: the columns, the
//! charts, the axis treatment and the transport are literally the same code, so
//! nothing can drift between the tabs.
//!
//! **What this module does not own.** It draws no colour of its own
//! (`design_tokens`), no button, badge, segmented control or letter-spaced label of
//! its own (the component layer), and no axis, tick, dash or range mapping of its own
//! (`draw_chart_primitives`). What it does own is the two-arm line drawing itself:
//! `draw_cumulative_race_chart::draw` is fixed to `Arm::ALL` and to the best-stock
//! crossover, so it cannot draw a two-arm race against an arbitrary reference arm.
//! That parameterisation belongs to the chart module and is escalated rather than
//! taken here.

use crate::model::derive_guessed_lane_setup::{
    GuessedLane, GuessedRightOutcome, gap_seconds, guessed_right_outcome, guessed_wrong_outcome,
    stock_arm_for,
};
use crate::theme::design_tokens::{
    BLAZE, CARD_GUTTER, CHIP_RADIUS, DIM, FLAME_1, GLYPH_SEP, HAIRLINE, LEADER_BORDER,
    LOG_BACKGROUND, MUTED, OP_RADIUS, PANEL2, SIZE_BODY_SMALL, SIZE_CAPTION, SIZE_CLOCK,
    SIZE_MONO_CAPTION, SIZE_MONO_SMALL, SIZE_MONO_TINY, SIZE_PAGE_TITLE, SIZE_RESULT_FIGURE, TEXT,
    body, card, display, lerp_colour, mono, mono_bold,
};
use crate::components::ease_hover::hover_t;
use crate::components::layout_prose::wrapped;
use crate::components::draw_transport::draw_transport;
use crate::model::format_measurements::{clock_seconds, milliseconds_per_step, seconds, signed_seconds};
use crate::components::draw_badge::{BadgeTone, badge_size, draw_badge};
use crate::charts::draw_chart_primitives::{
    dashed_polyline, draw_axis_frame, draw_x_tick, draw_y_tick, map_range, nice_tick_step,
};
use crate::charts::draw_cumulative_race_chart::{arm_colour, draw_diamond, forecast_horizon};
use crate::components::draw_letter_spaced_label::{draw_letter_spaced_label_bounded, em_spacing};
use crate::components::draw_speed_selector::draw_speed_selector;
use crate::model::load_measured_rates::MeasuredRates;
use crate::components::place_row_with_left_and_right::{place_row, text_width};
use crate::pages::render_lane_cockpit::LaneCockpitState;
use crate::model::simulate_race_from_measured_rates::{Arm, PlannerPhase, RaceModel};
use egui::{
    Align, Align2, Color32, CornerRadius, Layout, Painter, Pos2, Rect, Sense, Stroke, StrokeKind,
    Ui, Vec2,
};

/// Everything a guessed lane keeps between frames.
///
/// The race itself is a [`LaneCockpitState`], reused rather than reimplemented: it
/// already owns the step clock, the play/pause flag, the speed multiplier and the
/// step-to-wall-clock mapping that makes two arms comparable at all. This struct adds
/// only what is specific to a guessed lane - which of the two lanes it is, and which
/// architecture the picker currently has selected.
pub struct GuessedLaneState {
    pub lane: GuessedLane,
    pub race: LaneCockpitState,
    pub arch_key: String,
}

impl GuessedLaneState {
    pub fn new(lane: GuessedLane, rates: &MeasuredRates, arch_key: String) -> Self {
        let arch = rates
            .architecture(&arch_key)
            .expect("a guessed lane is only ever built from a key the bundle carries")
            .clone();
        Self {
            lane,
            race: LaneCockpitState::new(RaceModel::new(arch), rates.provenance.measured.clone()),
            arch_key,
        }
    }

    /// Points the lane at a different architecture and restarts the race.
    ///
    /// A restart rather than a carry-over, because the step clock means different
    /// things on different workloads: 400 steps of the elementwise chain is a second
    /// and a half of training while 400 steps of the residual MLP is nearly a minute.
    /// Carrying the step across would show one lane mid-race and the other settled,
    /// with no way for a viewer to tell why.
    pub fn select_architecture(&mut self, rates: &MeasuredRates, key: &str) {
        let Some(arch) = rates.architecture(key) else {
            return;
        };
        if key == self.arch_key {
            return;
        }
        self.arch_key = key.to_string();
        self.race = LaneCockpitState::new(
            RaceModel::new(arch.clone()),
            rates.provenance.measured.clone(),
        );
    }

    pub fn model(&self) -> &RaceModel {
        &self.race.model
    }

    /// The stock arm this lane races against, derived from the rates.
    pub fn stock_arm(&self) -> Arm {
        stock_arm_for(self.model(), self.lane)
    }
}

// ── layout constants, all of them measured against the app's floor size ──────────

/// The narrowest window the app supports is 1080x720, and with the rail expanded that
/// leaves under 800pt of content width. Below this the explanation column is dropped
/// under the race rather than beside it, because two columns of 130pt each would be
/// unreadable in both.
const SIDE_BY_SIDE_MIN_WIDTH: f32 = 700.0;
const EXPLAIN_MIN_WIDTH: f32 = 250.0;
const EXPLAIN_MAX_WIDTH: f32 = 360.0;
const HEAD_HEIGHT: f32 = 50.0;
const PICKER_HEIGHT: f32 = 30.0;
const CONTROLS_HEIGHT: f32 = 34.0;
const ARM_COLUMN_MIN_HEIGHT: f32 = 138.0;
const ARM_COLUMN_MAX_HEIGHT: f32 = 176.0;
const CHART_MIN_HEIGHT: f32 = 150.0;
/// `design_tokens::card`'s own inner margin, doubled. Reserving by formula is what
/// the lane's legend overflow trap was about, so this is stated once and used
/// everywhere a card's inner width is derived.
const CARD_PADDING: f32 = 32.0;
/// How much clear window this page keeps to the right of its widest card.
///
/// **`available_width()` is not a promise about the window.** Measured at 1080x720
/// with the rail expanded, the shell handed this page a content rectangle ending 8pt
/// from the right window edge while the shell's own margin is 28pt, and the
/// explanation card landed exactly there - the same shortfall behind the lane's
/// recorded right-edge defect. A page cannot fix the shell and does not have to: the
/// window's own right edge is knowable from the context, so the content width is
/// capped against it and the trailing inset is guaranteed rather than inherited.
/// `MIN_EDGE_INSET` is the law's floor; the extra 8pt is headroom so a rounding
/// difference cannot land the page exactly on it.
const TRAILING_INSET: f32 = crate::theme::design_tokens::MIN_EDGE_INSET + 8.0;

pub fn render(
    ui: &mut Ui,
    state: &mut GuessedLaneState,
    rates: &MeasuredRates,
    reduced_motion: bool,
) {
    // Advance before drawing, so the clocks and the lines agree within one frame.
    let dt = ui.ctx().input(|i| i.stable_dt) as f64;
    state.race.advance(dt);
    // Switching workloads eases the whole lane in rather than snapping every figure
    // at once - the owner's "text just disappears and reappears" note, closed at the
    // page level so every column, chart and explanation inherits it together.
    let fade = crate::components::fade_content_on_change::changed_fade(
        ui,
        "guessed-lane-workload",
        &state.arch_key,
        reduced_motion,
    );
    ui.multiply_opacity(fade);
    if state.race.playing {
        if reduced_motion {
            ui.ctx()
                .request_repaint_after(std::time::Duration::from_millis(200));
        } else {
            ui.ctx().request_repaint();
        }
    }

    // Derived while the layout is still top-down. `available_width` inside a
    // horizontal layout reports the parent's remaining space, which is effectively
    // unbounded - the single most expensive mistake this crate has made.
    let window_right = ui.ctx().viewport_rect().right();
    let content_left = ui.max_rect().left();
    let content_width = ui
        .available_width()
        .min(window_right - content_left - TRAILING_INSET)
        .max(320.0);

    draw_head(ui, state, content_width);
    ui.add_space(8.0);
    draw_workload_picker(ui, state, rates, content_width);
    ui.add_space(CARD_GUTTER);

    // **Measured, not assumed.** Reserving by formula is what pushed the transport off
    // the bottom of the window at 1080x720: the head block is allocated at
    // `HEAD_HEIGHT` but grows when its subhead wraps to two lines, and every row below
    // it moved down by the difference. Worse, a non-scrolling page that overflows does
    // not report an error - egui culls the widget below the fold and the layout
    // instrument, which only collects PAINTED shapes, reports the page clean. Reading
    // the height that is genuinely left cannot go stale that way.
    let visible_body = (ui.available_height() - CONTROLS_HEIGHT - CARD_GUTTER).max(240.0);
    // The body SCROLLS rather than shrinking, since 2026-08-24. This page used to be
    // the only non-scrolling one: at a short window it fitted by silently dropping
    // its own content — three height-gated blocks in the explanation column, and the
    // verdict cards clipped mid-sentence at the window edge in the owner's own
    // screenshots. The floor below is the height at which every block genuinely fits
    // (the explanation column's whole stack measures ~570pt with the across-workloads
    // table in); a taller window still fills exactly as before, so at full size the
    // scroll never engages and the edge fades correctly never appear.
    let body_height = visible_body.max(620.0);

    let side_by_side = content_width >= SIDE_BY_SIDE_MIN_WIDTH;
    let explain_width = if side_by_side {
        (content_width * 0.31).clamp(EXPLAIN_MIN_WIDTH, EXPLAIN_MAX_WIDTH)
    } else {
        content_width
    };
    let race_width = if side_by_side {
        content_width - explain_width - CARD_GUTTER
    } else {
        content_width
    };

    let scroll_out = egui::ScrollArea::vertical()
        .auto_shrink([false, false])
        .id_salt("guessed-lane-body")
        .max_height(visible_body + CARD_GUTTER)
        .show(ui, |ui| {
    if side_by_side {
        // **The row's height is claimed, not negotiated.** `allocate_ui_with_layout`
        // grows to whatever its content turns out to need, so an explanation card one
        // line taller than its allocation silently made the whole row taller and
        // pushed the transport off the bottom of the window - where egui culled it and
        // every geometry law reported the page clean. Allocating the rectangle first
        // and drawing each side INTO it with `scope_builder` means neither side can
        // move the other, and an overrun clips visibly instead of vanishing something.
        let clip = ui.clip_rect();
        let (row, _) = ui.allocate_exact_size(
            Vec2::new(content_width, body_height),
            Sense::hover(),
        );
        let race_rect =
            Rect::from_min_size(row.min, Vec2::new(race_width, body_height));
        let explain_rect = Rect::from_min_size(
            Pos2::new(row.left() + race_width + CARD_GUTTER, row.top()),
            Vec2::new(explain_width, body_height),
        );
        // `new_child` rather than `scope_builder`: the two differ in exactly one line,
        // and it is the line that matters here. `scope_builder` calls
        // `advance_cursor_after_rect` on the way out, so a side drawn into an
        // already-allocated rectangle is charged for its height a SECOND time and the
        // parent cursor ends up below both. Measured: the cursor finished at y=760 in a
        // 720pt window with a 490pt body, and the transport landed off the bottom.
        // `new_child` leaves the parent cursor where `allocate_exact_size` put it.
        {
            let mut race_ui = ui.new_child(
                egui::UiBuilder::new()
                    .max_rect(race_rect)
                    .layout(Layout::top_down(Align::LEFT)),
            );
            race_ui.set_clip_rect(race_rect.intersect(clip));
            draw_race_side(&mut race_ui, state, race_width, body_height);
        }
        {
            let mut explain_ui = ui.new_child(
                egui::UiBuilder::new()
                    .max_rect(explain_rect)
                    .layout(Layout::top_down(Align::LEFT)),
            );
            explain_ui.set_clip_rect(explain_rect.intersect(clip));
            draw_explanation(&mut explain_ui, state, rates, explain_width, body_height);
        }
    } else {
        // Narrow: the same two blocks stacked, each at its own comfortable height —
        // the page scrolls, so neither has to starve the other any more. The old
        // 0.66/0.34 split gave the explanation ~150pt at the floor window, which
        // crushed a card carrying a heading, two cases and a verdict.
        draw_race_side(ui, state, content_width, 540.0);
        ui.add_space(CARD_GUTTER);
        draw_explanation(ui, state, rates, content_width, 620.0);
    }
    ui.add_space(CARD_GUTTER);
        });
    crate::components::draw_scroll_edge_fades::fade_scroll_edges(
        ui,
        &scroll_out,
        crate::components::draw_scroll_edge_fades::PAGE_FADE,
    );

    draw_controls(ui, state, content_width);
}

// ── the head ────────────────────────────────────────────────────────────────────

fn draw_head(ui: &mut Ui, state: &GuessedLaneState, width: f32) {
    let model = state.model();
    let arch = model.architecture();
    ui.allocate_ui_with_layout(
        Vec2::new(width, HEAD_HEIGHT),
        Layout::top_down(Align::LEFT),
        |ui: &mut Ui| {
            ui.set_width(width);
            ui.horizontal(|ui: &mut Ui| {
                ui.label(
                    egui::RichText::new(headline(state))
                        .font(display(SIZE_PAGE_TITLE))
                        .color(TEXT),
                );
                ui.add_space(10.0);
                ui.label(
                    egui::RichText::new(&arch.shape)
                        .font(mono(SIZE_MONO_CAPTION))
                        .color(DIM),
                );
            });
            ui.add_space(3.0);
            ui.label(
                egui::RichText::new(subhead(state))
                    .font(body(SIZE_BODY_SMALL))
                    .color(MUTED),
            );
        },
    );
}

/// The page title. Stated as what the viewer did rather than as a verdict, because
/// the verdict is the thing the race is about to demonstrate.
fn headline(state: &GuessedLaneState) -> String {
    let setting = setting_name(state.stock_arm());
    match state.lane {
        GuessedLane::Right => format!("You guessed right: {setting}"),
        GuessedLane::Wrong => format!("You guessed wrong: {setting}"),
    }
}

fn subhead(state: &GuessedLaneState) -> String {
    let model = state.model();
    let arm = state.stock_arm();
    match state.lane {
        GuessedLane::Right => {
            "The correct setting for this workload, and you already had it. This is the one lane where Blaze cannot win on the settled rate, so it is the honest test of what measuring costs.".to_string()
        }
        GuessedLane::Wrong => format!(
            "{} is the faster setting here by {:.1}x, and stock Burn gives you no way to find that out except by running both. Blaze runs them for you.",
            setting_name(model.best_stock_arm()),
            model.rate_ms(arm) / model.rate_ms(model.best_stock_arm())
        ),
    }
}

fn setting_name(arm: Arm) -> &'static str {
    match arm {
        Arm::StockFull => "fusion on",
        Arm::StockNone => "fusion off",
        Arm::Blaze => "adaptive",
    }
}

// ── the workload picker ─────────────────────────────────────────────────────────

/// Any of the bundled architectures, on either lane.
///
/// The picker reuses the transport's own segmented control rather than growing a
/// second one that looks nearly the same. That component is keyed on `f64` values, so
/// the index is passed as the value and mapped back on the way out - which is a small
/// wart, recorded rather than worked around, because the honest fix is a generic
/// segmented control and that belongs to the component layer.
fn draw_workload_picker(
    ui: &mut Ui,
    state: &mut GuessedLaneState,
    rates: &MeasuredRates,
    width: f32,
) {
    let keys = rates.keys();
    let options: Vec<(f64, &str)> = keys
        .iter()
        .enumerate()
        .map(|(i, key)| {
            (
                i as f64,
                rates
                    .architecture(key)
                    .map(|a| a.label.as_str())
                    .unwrap_or(*key),
            )
        })
        .collect();
    let selected = keys
        .iter()
        .position(|k| *k == state.arch_key)
        .unwrap_or(0) as f64;

    ui.allocate_ui_with_layout(
        Vec2::new(width, PICKER_HEIGHT),
        Layout::left_to_right(Align::Center),
        |ui: &mut Ui| {
            ui.label(
                egui::RichText::new("WORKLOAD")
                    .font(mono(SIZE_MONO_TINY))
                    .color(DIM),
            );
            ui.add_space(8.0);
            if let Some(picked) = draw_speed_selector(ui, &options, selected)
                && let Some(key) = keys.get(picked as usize)
            {
                let key = (*key).to_string();
                state.select_architecture(rates, &key);
            }
        },
    );
}

// ── the race: two arm columns above two charts ──────────────────────────────────

fn draw_race_side(ui: &mut Ui, state: &GuessedLaneState, width: f32, height: f32) {
    let column_height = (height * 0.33).clamp(ARM_COLUMN_MIN_HEIGHT, ARM_COLUMN_MAX_HEIGHT);

    let column_width = ((width - CARD_GUTTER) * 0.5).max(120.0);
    let row = ui.allocate_ui_with_layout(
        Vec2::new(width, column_height),
        Layout::left_to_right(Align::TOP),
        |ui: &mut Ui| {
            ui.spacing_mut().item_spacing.x = CARD_GUTTER;
            draw_arm_column(ui, state, state.stock_arm(), column_width, column_height);
            draw_arm_column(ui, state, Arm::Blaze, column_width, column_height);
        },
    );
    // A column card grows past its allocation when its description wraps to another
    // line, and at the floor size it does. The charts absorb the difference rather than
    // the page overflowing, which is the only one of the two that a viewer can see.
    let used = row.response.rect.height().max(column_height);
    ui.add_space(CARD_GUTTER);
    draw_chart_card(ui, state, width, (height - used - CARD_GUTTER).max(CHART_MIN_HEIGHT));
}

fn draw_arm_column(ui: &mut Ui, state: &GuessedLaneState, arm: Arm, width: f32, height: f32) {
    let model = state.model();
    let step = state.race.step;
    let leading = model.leader(step) == arm;
    // **The lead changing hands is this page's payoff, and it used to snap.** The
    // border was a two-way `if leading`, so at the crossover both columns swapped
    // their borders between two frames — the single moment the page exists to show,
    // drawn as a jump cut. It now eases through the same curve and tempo as every
    // hover in the app, so the losing column's warmth drains out while the winning
    // one's fills in, and the exchange is legible as an event rather than as a glitch.
    //
    // This is also the first caller to interpolate *to a translucent colour*:
    // `LEADER_BORDER` is `rgba(246,130,31,.6)`. It is what made `lerp_colour`'s alpha
    // handling load-bearing rather than theoretical.
    let lead_warmth = hover_t(ui, ui.id().with(("lead", arm.key())), leading);
    let frame = card().stroke(Stroke::new(
        1.0,
        lerp_colour(HAIRLINE, LEADER_BORDER, lead_warmth),
    ));
    ui.allocate_ui_with_layout(
        Vec2::new(width, height),
        Layout::top_down(Align::LEFT),
        |ui: &mut Ui| {
            frame.show(ui, |ui: &mut Ui| {
                let inner = (width - CARD_PADDING).max(60.0);
                ui.set_width(inner);
                ui.set_min_height(height - CARD_PADDING);

                // Title and badge share the row, so the title is bounded against the
                // badge's measured width rather than its own natural one. A
                // letter-spaced run cannot wrap, so an unbounded one paints over its
                // neighbour at the app's floor size.
                // Both of these rows are a wide left-hand item beside a measured
                // right-hand one, inside a card whose width is already decided. An
                // `ui.horizontal` here is the defect that put the explanation card
                // 8pt from the window edge: egui does not clip an over-wide row, it
                // grows the card, and the growth pushes every sibling right. `place_row`
                // bounds both halves against a width the caller already knows.
                let badge_text = arm_badge(state, arm);
                let title_font = mono_bold(SIZE_MONO_SMALL);
                let title_spacing = em_spacing(SIZE_MONO_SMALL, 0.08);
                let title_w = crate::components::draw_letter_spaced_label::letter_spaced_width(
                    ui.painter(),
                    arm.title(),
                    title_font.clone(),
                    title_spacing,
                );
                // **The badge is the first thing to go, not the title.** At 1080x720
                // with the rail open the column is 218pt wide inside its padding and
                // the badge alone wants 150 of it, which clipped the heading to
                // "BLAZE · A" - the same class of truncation the lane has recorded
                // against its own arm columns. Which arm a column is is the one thing
                // the column cannot afford to lose, so the badge is dropped whenever
                // keeping it would cost a legible title.
                let badge_w = badge_size(ui, badge_text).x;
                let badge_fits = inner - title_w - 12.0 >= badge_w;
                let badge_w = if badge_fits { badge_w } else { 0.0 };
                let title_row = ui.painter().fonts_mut(|f| f.row_height(&title_font)).max(14.0);
                place_row(
                    ui,
                    inner,
                    title_row,
                    badge_w,
                    |ui: &mut Ui| {
                        draw_letter_spaced_label_bounded(
                            ui,
                            arm.title(),
                            title_font.clone(),
                            if arm == Arm::Blaze { BLAZE } else { TEXT },
                            title_spacing,
                            (inner - badge_w - if badge_fits { 12.0 } else { 0.0 }).max(20.0),
                        );
                    },
                    |ui: &mut Ui| {
                        if badge_fits {
                            draw_badge(
                                ui,
                                badge_text,
                                if arm == Arm::Blaze {
                                    BadgeTone::Blaze
                                } else {
                                    BadgeTone::Neutral
                                },
                            );
                        }
                    },
                );

                ui.add_space(6.0);
                let clock_text = clock_seconds(model.cumulative_seconds(arm, step));
                let rate_text = rate_caption(model, arm, step);
                let rate_w = text_width(ui, &rate_text, mono(SIZE_MONO_CAPTION));
                // The clock is the one string on this page whose width is unbounded by
                // its own content: a residual MLP run reaches three digits of seconds,
                // and at the app's floor size that alone is wider than the column. The
                // font shrinks to fit rather than the card growing to accommodate it.
                let clock_font = fitted_clock_font(ui, &clock_text, (inner - rate_w - 10.0).max(40.0));
                let clock_row = ui.painter().fonts_mut(|f| f.row_height(&clock_font)).max(20.0);
                place_row(
                    ui,
                    inner,
                    clock_row,
                    rate_w,
                    |ui: &mut Ui| {
                        ui.label(
                            egui::RichText::new(&clock_text)
                                .font(clock_font.clone())
                                .color(if arm == Arm::Blaze { BLAZE } else { TEXT }),
                        );
                    },
                    |ui: &mut Ui| {
                        ui.label(
                            egui::RichText::new(&rate_text)
                                .font(mono(SIZE_MONO_CAPTION))
                                .color(MUTED),
                        );
                    },
                );

                ui.add_space(6.0);
                draw_plan_strip(ui, state, arm, inner);
                ui.add_space(6.0);
                ui.add(
                    egui::Label::new(
                        egui::RichText::new(arm_description(state, arm))
                            .font(body(SIZE_CAPTION))
                            .color(MUTED),
                    )
                    .wrap(),
                );
            });
        },
    );
}

/// The largest clock font that fits the room the column actually has.
///
/// Derived rather than a size per breakpoint: the constraint is the rendered width of
/// this particular number in this particular column, and both move independently.
fn fitted_clock_font(ui: &Ui, text: &str, available: f32) -> egui::FontId {
    let full = mono_bold(SIZE_CLOCK);
    let width = text_width(ui, text, full.clone());
    if width <= available || width <= 0.0 {
        return full;
    }
    mono_bold((SIZE_CLOCK * (available / width)).max(13.0))
}

fn arm_badge(state: &GuessedLaneState, arm: Arm) -> &'static str {
    match (arm, state.lane) {
        (Arm::Blaze, _) => "measures, then commits",
        (_, GuessedLane::Right) => "your guess, correct",
        (_, GuessedLane::Wrong) => "your guess, wrong",
    }
}

fn rate_caption(model: &RaceModel, arm: Arm, step: f64) -> String {
    if arm == Arm::Blaze {
        match model.planner_phase(step) {
            PlannerPhase::Warming => "warming".to_string(),
            PlannerPhase::Sampling => "measuring candidates".to_string(),
            PlannerPhase::Settled => milliseconds_per_step(model.rate_ms(Arm::Blaze)),
        }
    } else {
        milliseconds_per_step(model.rate_ms(arm))
    }
}

fn arm_description(state: &GuessedLaneState, arm: Arm) -> String {
    let model = state.model();
    let arch = model.architecture();
    if arm == Arm::Blaze {
            return match model.planner_phase(state.race.step) {
            PlannerPhase::Warming => {
                "Running the framework's own plan while the silicon warms. Nothing is judged cold."
                    .to_string()
            }
            PlannerPhase::Sampling => {
                "Rotating candidates on live training steps. Every step still trains; only the plan under it changes.".to_string()
            }
            PlannerPhase::Settled => format!(
                "Committed to {} {GLYPH_SEP} {}.",
                arch.blaze.decision, arch.blaze.winning_cut_label
            ),
        };
    }
    match state.lane {
        GuessedLane::Right => {
            "Set once, before step one, and never reconsidered. It happens to be right here, and nothing in the framework told you that.".to_string()
        }
        GuessedLane::Wrong => {
            "Set once and never reconsidered. It is the wrong position for this workload, and the run pays for it on every single step.".to_string()
        }
    }
}

/// The plan each arm is running, as blocks. Deliberately small: the card-class floor
/// in the layout inspector is 40pt tall by 60pt wide, so blocks this size read as part
/// of the card rather than as cards in their own right and the gutter law leaves their
/// internal spacing alone.
fn draw_plan_strip(ui: &mut Ui, state: &GuessedLaneState, arm: Arm, inner: f32) {
    let model = state.model();
    let arch = model.architecture();
    let ops = arch.op_count.max(1);
    let cuts: Vec<usize> = match arm {
        Arm::StockFull => Vec::new(),
        Arm::StockNone => (1..ops).collect(),
        Arm::Blaze => {
                    match model.planner_phase(state.race.step) {
                PlannerPhase::Settled => arch.blaze.winning_cuts.clone(),
                // Before it commits the strip shows the candidate currently under the
                // clock, cycling, so the column is visibly searching rather than
                // showing a plan it has not chosen.
                _ => {
                    let phase = (state.race.step / 40.0) as usize;
                    vec![1 + phase % ops.saturating_sub(1).max(1)]
                }
            }
        }
    };

    let height = 16.0f32;
    let (rect, _) = ui.allocate_exact_size(Vec2::new(inner, height), Sense::hover());
    let painter = ui.painter();
    let gap = 2.0f32;
    let block = ((inner - gap * (ops.saturating_sub(1)) as f32) / ops as f32).max(2.0);
    // A run of consecutive ops with no cut between them is one fused kernel, so it is
    // painted as one block: the strip shows kernels, not operations.
    let mut start = 0usize;
    let mut index = 0usize;
    while index < ops {
        let cut_after = cuts.contains(&(index + 1)) || index + 1 == ops;
        if cut_after {
            let x0 = rect.left() + start as f32 * (block + gap);
            let x1 = rect.left() + index as f32 * (block + gap) + block;
            let run = Rect::from_min_max(Pos2::new(x0, rect.top()), Pos2::new(x1, rect.bottom()));
            let fused = index > start;
            painter.rect_filled(
                run,
                CornerRadius::same(OP_RADIUS),
                if arm == Arm::Blaze && fused {
                    BLAZE.gamma_multiply(0.42)
                } else if fused {
                    arm_colour(arm).gamma_multiply(0.45)
                } else {
                    PANEL2
                },
            );
            painter.rect_stroke(
                run,
                CornerRadius::same(OP_RADIUS),
                Stroke::new(1.0, HAIRLINE),
                StrokeKind::Inside,
            );
            start = index + 1;
        }
        index += 1;
    }
}

// ── the charts ──────────────────────────────────────────────────────────────────

fn draw_chart_card(ui: &mut Ui, state: &GuessedLaneState, width: f32, height: f32) {
    card().show(ui, |ui: &mut Ui| {
        let inner = (width - CARD_PADDING).max(80.0);
        ui.set_width(inner);
        let usable = (height - CARD_PADDING).max(110.0);
        // Two charts, the cumulative race above the gap. The gap chart is the smaller
        // of the two because its shape is simple - one line against a zero rule - and
        // the race chart is where the eye spends its time.
        let head = 14.0f32;
        let race_height = ((usable - head * 2.0) * 0.58).max(60.0);
        let gap_height = (usable - head * 2.0 - race_height).max(46.0);

        chart_heading(ui, inner, "CUMULATIVE TRAINING TIME", head);
        let (race_rect, race_response) =
            ui.allocate_exact_size(Vec2::new(inner, race_height), Sense::hover());
        draw_two_arm_race_chart(ui.painter(), race_rect, state);
        let hover = race_response
            .hover_pos()
            .filter(|p| race_rect.contains(*p))
            .map(|p| p.x);

        chart_heading(ui, inner, gap_heading(state), head);
        let (gap_rect, gap_response) =
            ui.allocate_exact_size(Vec2::new(inner, gap_height), Sense::hover());
        draw_gap_chart(ui.painter(), gap_rect, state);
        let gap_hover = gap_response
            .hover_pos()
            .filter(|p| gap_rect.contains(*p))
            .map(|p| p.x);

        // Hover reveals values on whichever chart the pointer is over, and the readout
        // is drawn on BOTH charts so the two are read at the same step rather than
        // separately. A rule on one chart alone invites reading two different steps as
        // if they were one moment.
        if let Some(x) = hover.or(gap_hover) {
            draw_hover_readout(ui.painter(), race_rect, gap_rect, state, x);
        }
    });
}

fn chart_heading(ui: &mut Ui, inner: f32, text: &str, height: f32) {
    let (rect, _) = ui.allocate_exact_size(Vec2::new(inner, height), Sense::hover());
    crate::components::draw_letter_spaced_label::draw_letter_spaced_text(
        ui.painter(),
        rect.left_center(),
        Align2::LEFT_CENTER,
        text,
        mono_bold(SIZE_MONO_TINY),
        DIM,
        em_spacing(SIZE_MONO_TINY, 0.14),
    );
}

fn gap_heading(state: &GuessedLaneState) -> &'static str {
    match state.lane {
        // The heading forks on the workload's own outcome, because on the overtaking
        // default the fee-and-nothing-else claim would be false the moment the gap
        // crossed zero.
        GuessedLane::Right => match guessed_right_outcome(state.model()) {
            GuessedRightOutcome::FeeForever { .. } => {
                "THE GAP BLAZE IS BEHIND BY, WHICH IS THE FEE AND NOTHING ELSE"
            }
            GuessedRightOutcome::Repaid { .. } => {
                "THE GAP BLAZE IS BEHIND BY, UNTIL THE FEE IS REPAID"
            }
        },
        GuessedLane::Wrong => "THE GAP BLAZE IS AHEAD BY, WHICH ONLY EVER GROWS",
    }
}

/// The plot rectangle inside a chart area. One definition so the two charts and the
/// hover rule cannot disagree about where the axes are.
fn plot_of(area: Rect) -> Rect {
    Rect::from_min_max(
        Pos2::new(area.left() + 44.0, area.top() + 6.0),
        Pos2::new(area.right() - 10.0, area.bottom() - 16.0),
    )
}

fn draw_two_arm_race_chart(painter: &Painter, area: Rect, state: &GuessedLaneState) {
    let plot = plot_of(area);
    if plot.width() < 40.0 || plot.height() < 30.0 {
        return;
    }
    let model = state.model();
    let step = state.race.step;
    let arms = [state.stock_arm(), Arm::Blaze];
    let horizon = forecast_horizon(model, step);
    let y_max = arms
        .iter()
        .map(|a| model.cumulative_seconds(*a, horizon))
        .fold(0.0f64, f64::max)
        * 1.06;
    if y_max <= 0.0 {
        return;
    }
    let to_x = |s: f64| map_range(s, (0.0, horizon), (plot.left(), plot.right()));
    let to_y = |v: f64| map_range(v, (0.0, y_max), (plot.bottom(), plot.top()));

    draw_grid(painter, plot, y_max, horizon, |v| format!("{v:.0} s"));

    for arm in arms {
        let colour = arm_colour(arm).gamma_multiply(0.55);
        let points = sample_line(plot, step, horizon, false, |s| {
            Pos2::new(to_x(s), to_y(model.cumulative_seconds(arm, s)))
        });
        dashed_polyline(painter, &points, Stroke::new(1.4, colour), 5.0, 5.0);
    }

    // The crossover marker only appears where a crossing genuinely happens: Blaze
    // behind first, then ahead. On the wrong-guess lane Blaze leads from the warm-up,
    // so `crossover_step_vs` reports the settle step off a negative fee and drawing it
    // would mark a crossing that never occurred.
    if state.lane == GuessedLane::Right
        && let Some(n) = model.crossover_step_vs(state.stock_arm())
        && model.selection_fee_seconds_vs(state.stock_arm()) > 0.0
    {
        let x = to_x(n);
        let y = to_y(model.cumulative_seconds(Arm::Blaze, n));
        painter.line_segment(
            [Pos2::new(x, plot.top()), Pos2::new(x, plot.bottom())],
            Stroke::new(1.0, FLAME_1.gamma_multiply(0.25)),
        );
        draw_diamond(painter, Pos2::new(x, y), 5.0, FLAME_1);
        painter.text(
            Pos2::new(x, y - 12.0),
            Align2::CENTER_BOTTOM,
            if step >= n {
                format!("fee repaid at step {}", n.ceil() as u64)
            } else {
                format!("fee repaid, step {}", n.ceil() as u64)
            },
            mono(SIZE_MONO_TINY),
            if step >= n { FLAME_1 } else { MUTED },
        );
    }

    // Drawn through the same generalised as-run sampler the headline lane uses, so
    // both arms carry the visibly jagged three-layer walk. The honest wobble alone
    // is invisible at cumulative scale, which is why these lines used to look ruled.
    let jagged = crate::charts::draw_cumulative_race_chart::as_run_polylines_for(
        model,
        &arms,
        step.min(horizon),
        180,
        &to_x,
        &to_y,
    );
    for (i, arm) in arms.iter().enumerate() {
        if jagged[i].len() < 2 {
            continue;
        }
        let stroke = if *arm == Arm::Blaze { 2.4 } else { 1.5 };
        painter.add(egui::Shape::line(
            jagged[i].clone(),
            Stroke::new(stroke, arm_colour(*arm)),
        ));
    }

    if step > 0.0 && step <= horizon {
        for arm in arms {
            painter.circle_filled(
                Pos2::new(to_x(step), to_y(model.noisy_cumulative_seconds(arm, step))),
                if arm == Arm::Blaze { 3.0 } else { 2.0 },
                arm_colour(arm),
            );
        }
    }
    painter.text(
        plot.right_bottom() + Vec2::new(0.0, 13.0),
        Align2::RIGHT_TOP,
        "training steps",
        mono(SIZE_MONO_TINY),
        DIM,
    );
}

/// The gap between the two arms, signed so that up is always "Blaze is doing better".
///
/// This is the chart each lane exists for. On the right-hand lane it settles onto a
/// flat line below zero whose height IS the selection fee, so "the whole loss is the
/// fee" is a shape rather than a sentence. On the wrong-hand lane it is a straight
/// climb that never turns over, with the projection continuing past the live head.
fn draw_gap_chart(painter: &Painter, area: Rect, state: &GuessedLaneState) {
    let plot = plot_of(area);
    if plot.width() < 40.0 || plot.height() < 26.0 {
        return;
    }
    let model = state.model();
    let arm = state.stock_arm();
    let step = state.race.step;
    let horizon = forecast_horizon(model, step);

    // The y-domain must cover the WHOLE curve, not its endpoints. On the
    // right-hand lane with a crossover the gap is V-shaped — down to the full
    // fee at settle, back up past zero — so both endpoints miss the vertex:
    // the old two-sample domain read 0.26 s where the vertex sat at 0.43 s,
    // and the unclipped projection drew straight through the plot's bottom
    // edge (measured on attention, 2026-08-24). The curve is piecewise linear
    // between the model's knots, so a dense sample brackets its extremes to
    // well inside the padding.
    let mut gap_lo = 0.0f64;
    let mut gap_hi = 0.0f64;
    for i in 0..=64 {
        let g = gap_seconds(model, arm, horizon * i as f64 / 64.0);
        gap_lo = gap_lo.min(g);
        gap_hi = gap_hi.max(g);
    }
    // The vertex EXACTLY, folded into the sampled range. A sentinel measured the
    // sampled minimum drifting non-monotonically as the horizon stretched the 65
    // samples apart — the axis label understated the fee by up to 8.3% while the
    // sidebar quoted it exactly, two numbers for one quantity in one frame. This
    // is the third appearance of the same root defect (reading a chart's own
    // samples for a number the model computes exactly), so the exact value now
    // anchors both the domain and the label, and sampling only fills in shape.
    let exact_fee_gap = -model.selection_fee_seconds_vs(arm);
    if state.lane == GuessedLane::Right {
        gap_lo = gap_lo.min(exact_fee_gap);
    }
    gap_hi = gap_hi.max(gap_seconds(model, arm, horizon));
    let span = (gap_hi - gap_lo).max(1e-6);
    let (y_lo, y_hi) = (gap_lo - span * 0.16, gap_hi + span * 0.16);
    let to_x = |s: f64| map_range(s, (0.0, horizon), (plot.left(), plot.right()));
    let to_y = |v: f64| map_range(v, (y_lo, y_hi), (plot.bottom(), plot.top()));

    draw_axis_frame(painter, plot);
    let zero = to_y(0.0);
    painter.line_segment(
        [Pos2::new(plot.left(), zero), Pos2::new(plot.right(), zero)],
        Stroke::new(1.0, HAIRLINE),
    );
    painter.text(
        Pos2::new(plot.left() - 6.0, zero),
        Align2::RIGHT_CENTER,
        "0 s",
        mono(9.5),
        DIM,
    );
    // The labelled extreme comes from the MODEL, never from the samples: on the
    // right lane it is the exact fee (the number this lane exists to show, and
    // the same source the sidebar quotes, so the frame cannot disagree with
    // itself); on the wrong lane it is the exact gap at the horizon.
    let extreme_label = if state.lane == GuessedLane::Right {
        exact_fee_gap
    } else {
        gap_seconds(model, arm, horizon)
    };
    painter.text(
        Pos2::new(plot.left() - 6.0, to_y(extreme_label)),
        Align2::RIGHT_CENTER,
        format!("{extreme_label:+.2} s"),
        mono(9.5),
        DIM,
    );
    let x_step = nice_tick_step(horizon, 4.0);
    let mut s = 0.0;
    while s <= horizon + x_step * 0.5 {
        // A tick label inside the axis caption's clearance at the right edge would
        // draw into "training steps" (measured on attention: "800" overlapped it).
        // The gridline still lands; the label yields.
        let text = if to_x(s) < plot.right() - 82.0 { format!("{s:.0}") } else { String::new() };
        draw_x_tick(painter, plot, to_x(s), &text);
        s += x_step;
    }

    // Lines clip to the plot. The domain above should make this unreachable;
    // it exists so a shimmer excursion or a future domain bug degrades to a
    // trimmed line instead of painting through the axis and the pane below.
    let line_painter = painter.with_clip_rect(plot.expand2(Vec2::new(1.0, 2.0)));
    let forecast = sample_line(plot, step, horizon, false, |s| {
        Pos2::new(to_x(s), to_y(gap_seconds(model, arm, s)))
    });
    dashed_polyline(
        &line_painter,
        &forecast,
        Stroke::new(1.4, BLAZE.gamma_multiply(0.5)),
        5.0,
        5.0,
    );
    // The drawn gap is the difference of the two drawn lines, so the shape here and
    // the shape above cannot disagree. `RaceModel::noisy_advantage_seconds` computes
    // the same thing against the BEST stock arm specifically, which is the wrong
    // reference on the wrong-guess lane, so the subtraction happens here instead.
    // The gap line gets a bounded screen-space shimmer on top of the honest noise:
    // the displacement is always smaller than the line's own distance to the zero
    // axis, so the drawn gap can never fake a sign change - a crossing stays exactly
    // where the arithmetic puts it.
    let zero_y = to_y(0.0);
    let shimmer = |s: f64, y: f32| {
        let amp = 2.2f32.min((y - zero_y).abs() * 0.35);
        y + amp
            * crate::model::sample_step_time_noise::per_step_noise(9000.0, s) as f32
    };
    let live = sample_line(plot, step, horizon, true, |s| {
        let y = to_y(
            model.noisy_cumulative_seconds(arm, s)
                - model.noisy_cumulative_seconds(Arm::Blaze, s),
        );
        Pos2::new(to_x(s), shimmer(s, y))
    });
    if live.len() >= 2 {
        line_painter.add(egui::Shape::line(live, Stroke::new(2.2, BLAZE)));
    }
    painter.text(
        plot.right_top() + Vec2::new(-2.0, 1.0),
        Align2::RIGHT_TOP,
        gap_projection_caption(state, horizon),
        mono(SIZE_MONO_TINY),
        MUTED,
    );
}

/// What the dashed half of the gap chart is claiming, in words and a number.
fn gap_projection_caption(state: &GuessedLaneState, horizon: f64) -> String {
    let model = state.model();
    let arm = state.stock_arm();
    match state.lane {
        GuessedLane::Right => match guessed_right_outcome(model) {
            // Same phase gate as the footer. Before the planner commits, the dashed
            // line is not flat yet and "flat from here" would be describing a
            // different part of the curve than the one it is drawn over.
            GuessedRightOutcome::FeeForever { fee_seconds }
                if model.planner_phase(state.race.step) != PlannerPhase::Settled =>
            {
                format!("settles flat at {fee_seconds:.2} s, and stays there")
            }
            GuessedRightOutcome::FeeForever { fee_seconds } => {
                format!("flat at {fee_seconds:.2} s from here, forever")
            }
            GuessedRightOutcome::Repaid { crossover_step, .. } => {
                format!("crosses zero at step {}", crossover_step.ceil() as u64)
            }
        },
        GuessedLane::Wrong => format!(
            "{:+.1} s by step {}, and still climbing",
            gap_seconds(model, arm, horizon),
            horizon as u64
        ),
    }
}

/// Samples a curve across the plot. `per_pixel` picks the resolution: the drawn line
/// carries a wobble with a period of tens of steps, so it is sampled at one point per
/// pixel column and cannot alias, while the exact forecast is piecewise linear and
/// needs almost nothing.
fn sample_line(
    plot: Rect,
    step: f64,
    horizon: f64,
    per_pixel: bool,
    at: impl Fn(f64) -> Pos2,
) -> Vec<Pos2> {
    let (from, to) = if per_pixel {
        (0.0, step.min(horizon))
    } else {
        (step, horizon)
    };
    if to <= from {
        return Vec::new();
    }
    let count = if per_pixel {
        (plot.width().ceil() as usize).clamp(64, 4096)
    } else {
        64
    };
    (0..count)
        .map(|i| at(from + (to - from) * i as f64 / (count - 1).max(1) as f64))
        .collect()
}

fn draw_grid(
    painter: &Painter,
    plot: Rect,
    y_max: f64,
    horizon: f64,
    label: impl Fn(f64) -> String,
) {
    let label_row = painter.fonts_mut(|f| f.row_height(&mono(9.5)));
    let y_ticks = (plot.height() / (label_row * 2.2)).clamp(2.0, 4.0);
    let y_step = nice_tick_step(y_max, y_ticks as f64);
    let mut v = 0.0;
    while v <= y_max + y_step * 0.5 {
        let y = map_range(v, (0.0, y_max), (plot.bottom(), plot.top()));
        // A tick that lands within a label's height of the plot's top edge would
        // draw its text into the chart heading above (measured: attention's "40 s"
        // overlapped "CUMULATIVE TRAINING TIME"). The gridline is still worth
        // drawing there; the label is not.
        if y - plot.top() >= label_row * 0.8 || v == 0.0 {
            draw_y_tick(painter, plot, y, &label(v), v > 0.0);
        } else {
            draw_y_tick(painter, plot, y, "", v > 0.0);
        }
        v += y_step;
    }
    let x_step = nice_tick_step(horizon, 5.0);
    let mut s = 0.0;
    while s <= horizon + x_step * 0.5 {
        let x = map_range(s, (0.0, horizon), (plot.left(), plot.right()));
        // Same right-edge caption clearance as the race chart above.
        let text = if x < plot.right() - 82.0 { format!("{s:.0}") } else { String::new() };
        draw_x_tick(painter, plot, x, &text);
        s += x_step;
    }
    draw_axis_frame(painter, plot);
}

/// The hover rule and its readouts, drawn on both charts at once.
fn draw_hover_readout(
    painter: &Painter,
    race: Rect,
    gap: Rect,
    state: &GuessedLaneState,
    pointer_x: f32,
) {
    let model = state.model();
    let arm = state.stock_arm();
    let plot = plot_of(race);
    let horizon = forecast_horizon(model, state.race.step);
    let x = pointer_x.clamp(plot.left(), plot.right());
    let at_step = ((x - plot.left()) / plot.width().max(1.0)) as f64 * horizon;

    for area in [race, gap] {
        let p = plot_of(area);
        painter.line_segment(
            [Pos2::new(x, p.top()), Pos2::new(x, p.bottom())],
            Stroke::new(1.0, FLAME_1.gamma_multiply(0.45)),
        );
    }

    let lines = [
        format!("step {}", at_step.round() as u64),
        format!(
            "{}  {:.2} s",
            short_arm_name(arm),
            model.cumulative_seconds(arm, at_step)
        ),
        format!(
            "blaze  {:.2} s",
            model.cumulative_seconds(Arm::Blaze, at_step)
        ),
        format!("gap  {:+.2} s", gap_seconds(model, arm, at_step)),
    ];
    let font = mono(SIZE_MONO_TINY);
    let width = lines
        .iter()
        .map(|l| painter.layout_no_wrap(l.clone(), font.clone(), TEXT).size().x)
        .fold(0.0f32, f32::max)
        + 14.0;
    let row = painter.fonts_mut(|f| f.row_height(&font)) + 1.0;
    let height = row * lines.len() as f32 + 10.0;
    // Flips to the left of the rule when there is not room on the right, so the box
    // is never drawn outside the card.
    let left = if x + 8.0 + width <= plot.right() {
        x + 8.0
    } else {
        (x - 8.0 - width).max(plot.left())
    };
    let top = plot.top().max(race.top() + 2.0);
    let box_rect = Rect::from_min_size(Pos2::new(left, top), Vec2::new(width, height));
    painter.rect_filled(box_rect, CornerRadius::same(4), LOG_BACKGROUND);
    painter.rect_stroke(
        box_rect,
        CornerRadius::same(4),
        Stroke::new(1.0, HAIRLINE),
        StrokeKind::Inside,
    );
    for (i, line) in lines.iter().enumerate() {
        painter.text(
            Pos2::new(box_rect.left() + 7.0, box_rect.top() + 5.0 + row * i as f32),
            Align2::LEFT_TOP,
            line,
            font.clone(),
            if i == 0 { DIM } else { TEXT },
        );
    }
}

fn short_arm_name(arm: Arm) -> &'static str {
    match arm {
        Arm::StockFull => "fusion on",
        Arm::StockNone => "fusion off",
        Arm::Blaze => "blaze",
    }
}

// ── the explanation ─────────────────────────────────────────────────────────────

/// The plain-words half of the page, beside the numbers rather than under them.
///
/// Every sentence here is derived from the model. Nothing in this block is a claim
/// the arithmetic does not already make, which is what lets the copy stay honest when
/// the picker moves to a workload with a different shape of answer.
fn draw_explanation(
    ui: &mut Ui,
    state: &GuessedLaneState,
    rates: &MeasuredRates,
    width: f32,
    height: f32,
) {
    let model = state.model();
    let arm = state.stock_arm();
    let step = state.race.step;
    card().show(ui, |ui: &mut Ui| {
        let inner = (width - CARD_PADDING).max(80.0);
        ui.set_width(inner);
        ui.set_min_height((height - CARD_PADDING).max(120.0));

        let (figure, figure_caption, tone) = headline_figure(state);
        ui.label(
            egui::RichText::new(figure)
                .font(mono_bold(SIZE_RESULT_FIGURE))
                .color(tone),
        );
        ui.label(
            egui::RichText::new(figure_caption)
                .font(mono(SIZE_MONO_TINY))
                .color(DIM),
        );
        ui.add_space(9.0);
        wrapped(ui, inner, &explanation_body(state), body(SIZE_CAPTION), MUTED);
        ui.add_space(10.0);

        // Two stacked cases with a badge each, rather than a bullet list. The owner's
        // ledger asks for the badge idiom over bullets wherever a page states a set of
        // cases, and this is that shape at column width.
        for (tone, badge, text) in cases(state) {
            ui.horizontal(|ui: &mut Ui| {
                draw_badge(ui, badge, tone);
            });
            ui.add_space(3.0);
            wrapped(ui, inner, &text, body(SIZE_CAPTION), MUTED);
            ui.add_space(8.0);
        }

        // **Everything below this line is drawn only if the room is genuinely there.**
        //
        // The card is clipped to its column, so an overrun truncates a heading in half
        // rather than pushing the transport off the window - a better failure, and
        // still an ugly one. Each optional block is therefore measured against the
        // space actually left before it is drawn, so the card ends on a finished block
        // at every size instead of mid-row. The order is a priority order: the figure,
        // the prose and the two cases are the argument and are never dropped; these
        // three support it and go in reverse order of how much they add.
        //
        // The thresholds are each block's own measured need rather than a window size,
        // so a future typeface change or a fifth architecture re-decides this on its
        // own instead of silently overflowing whatever breakpoint was written here.
        let row = ui.painter().fonts_mut(|f| f.row_height(&mono(SIZE_MONO_TINY)));
        let rates_needed = row * 5.0 + 28.0;
        if ui.available_height() > rates_needed {
            draw_rate_comparison(ui, state, inner);
        }

        let readout_needed = row * 2.0 + 10.0;
        if ui.available_height() > readout_needed {
            ui.add_space(8.0);
            ui.label(
                egui::RichText::new(live_readout(model, arm, step))
                    .font(mono(SIZE_MONO_TINY))
                    .color(MUTED),
            );
        }

        let across_needed = row * (rates.architectures.len() as f32 + 3.0) + 26.0;
        if ui.available_height() > across_needed + 12.0 {
            ui.add_space(12.0);
            draw_across_workloads(ui, state, rates, inner);
        }
    });
}

/// The one number this lane is about, and the words under it.
fn headline_figure(state: &GuessedLaneState) -> (String, String, Color32) {
    let model = state.model();
    let arm = state.stock_arm();
    match state.lane {
        GuessedLane::Right => match guessed_right_outcome(model) {
            GuessedRightOutcome::FeeForever { fee_seconds } => (
                seconds(fee_seconds),
                "the entire cost of measuring, paid once".to_string(),
                MUTED,
            ),
            GuessedRightOutcome::Repaid {
                fee_seconds,
                crossover_step,
                ..
            } => (
                seconds(fee_seconds),
                format!("paid once, repaid by step {}", crossover_step.ceil() as u64),
                BLAZE,
            ),
        },
        GuessedLane::Wrong => (
            milliseconds_per_step(guessed_wrong_outcome(model).gap_gain_ms_per_step),
            format!(
                "wasted on every step, against {}",
                setting_name(arm)
            ),
            BLAZE,
        ),
    }
}

fn explanation_body(state: &GuessedLaneState) -> String {
    let model = state.model();
    let best = model.best_stock_arm();
    match state.lane {
        GuessedLane::Right => match guessed_right_outcome(model) {
            GuessedRightOutcome::FeeForever { fee_seconds } => format!(
                "Blaze measured the candidates, found that {} really is the fastest plan here, and committed to it. Its settled rate is now identical to yours, so the gap stops moving: {fee_seconds:.2} s, forever. That is the worst Blaze can ever do, because the framework's own plan is always one of the candidates it measures.",
                setting_name(best)
            ),
            GuessedRightOutcome::Repaid { crossover_step, gain_ms_per_step, .. } => format!(
                "Even against the correct setting, Blaze found a plan the switch cannot express at either position. It runs {gain_ms_per_step:.1} ms per step faster than your guess, so the fee is repaid at step {} and everything past that is profit.",
                crossover_step.ceil() as u64
            ),
        },
        GuessedLane::Wrong => format!(
            "Blaze measured both positions of the switch on live training steps, threw yours out, and committed to {}. From that point it saves {:.1} ms on every step, so the gap is not a lead it holds: it is a lead that grows for as long as the run continues. There is no step count at which your setting catches up.",
            setting_name(best),
            guessed_wrong_outcome(model).gap_gain_ms_per_step
        ),
    }
}

/// The two cases each lane has to state, as badge-plus-sentence rather than bullets.
fn cases(state: &GuessedLaneState) -> Vec<(BadgeTone, &'static str, String)> {
    let model = state.model();
    let arm = state.stock_arm();
    let best = model.best_stock_arm();
    let ab_seconds = model.cumulative_seconds(Arm::StockFull, 1200.0)
        + model.cumulative_seconds(Arm::StockNone, 1200.0);
    let blaze_seconds = model.cumulative_seconds(Arm::Blaze, 1200.0);
    match state.lane {
        GuessedLane::Right => vec![
            (
                BadgeTone::Neutral,
                "when this is the honest loss",
                "Only when you already knew the answer. Nothing in the framework tells you which position is right, so knowing it means someone measured it before you.".to_string(),
            ),
            (
                BadgeTone::Blaze,
                "what finding out costs instead",
                format!(
                    "Running both settings over 1200 steps to learn which one wins takes {ab_seconds:.1} s. Blaze takes {blaze_seconds:.1} s and answers it while training.",
                ),
            ),
        ],
        GuessedLane::Wrong => vec![
            (
                BadgeTone::Neutral,
                "how you would have known",
                format!(
                    "You would not. {} and {} are both one line of configuration and the framework ranks neither, so the only way to find out is to run both.",
                    setting_name(arm),
                    setting_name(best)
                ),
            ),
            (
                BadgeTone::Blaze,
                "and the gap has no ceiling",
                "The fee is paid once and the saving is paid per step, so every step past the crossover widens the gap. A longer run does not shrink this picture, it stretches it.".to_string(),
            ),
        ],
    }
}

/// The three rates on this workload, as bars.
///
/// The prose above says the switch matters; this says by how much, in one look. It
/// also fills the card, which at 1440x920 was otherwise a third of a column of
/// nothing - and the owner's standing note on this app is that it carries too much
/// prose and not enough showing.
///
/// Every bar is a measured milliseconds-per-step figure from the bundled rates. The
/// row the viewer's own guess sits on is marked, so the comparison is about them
/// rather than about three anonymous numbers.
/// The same lane's headline number on every bundled workload.
///
/// One workload proves nothing about a policy. This block is what turns "the fee is
/// small" from a claim about the elementwise chain into a claim a reader can check
/// against all four at once, without leaving the page or moving the picker - and it
/// is the honest direction to fill space in, because it invites the comparison rather
/// than repeating the one the page already made.
///
/// The figure it lists is the lane's own: the selection fee on the right-hand lane,
/// the gap after a fixed run on the wrong-hand lane. Both come from the same model
/// the race is drawn from, per architecture.
/// The transport's running verdict, against the arm THIS lane races.
///
/// Not `RaceModel::verdict_sentence`, and the difference is a correctness bug rather
/// than a stylistic one. That sentence is computed against the *best* stock arm, which
/// is the right reference on the headline lane and on the guessed-right lane, and the
/// wrong one on the guessed-wrong lane - where it printed "matched the best stock
/// setting (full fusion) and stays 0.39 s behind it" underneath a page whose entire
/// argument is that Blaze is 34 seconds AHEAD of the setting the viewer chose. Caught
/// by reading a capture; the page and its own footer disagreed.
fn lane_verdict(state: &GuessedLaneState) -> String {
    let model = state.model();
    let arm = state.stock_arm();
    let step = state.race.step;
    let gap = gap_seconds(model, arm, step);
    match state.lane {
        GuessedLane::Wrong => format!(
            "ahead of {} by {gap:.2} s, gaining {:.1} ms every step. Nothing about a longer run changes that direction.",
            setting_name(arm),
            guessed_wrong_outcome(model).gap_gain_ms_per_step
        ),
        GuessedLane::Right => match guessed_right_outcome(model) {
            // **Phase-gated, because the settled sentence is false while the planner
            // is still working.** "This gap has stopped moving" printed during the
            // warm-up and the sampling rotation, when the drawn gap is visibly still
            // opening - roughly nineteen seconds of wall clock after every restart at
            // 1x, on a page whose entire job is not overstating what Blaze does.
            GuessedRightOutcome::FeeForever { fee_seconds }
                if model.planner_phase(step) != PlannerPhase::Settled =>
            {
                format!(
                    "still measuring. Behind {} by {:.2} s so far, of an expected {fee_seconds:.2} s once the planner commits.",
                    setting_name(arm),
                    // Clamped: at step zero the gap is +0.0 and bare negation
                    // prints "-0.00 s" after the word "behind".
                    (-gap).max(0.0)
                )
            }
            GuessedRightOutcome::FeeForever { fee_seconds } => format!(
                "behind {} by {fee_seconds:.2} s, which is the selection fee and nothing else. The settled rate matches yours exactly, so this gap has stopped moving.",
                setting_name(arm)
            ),
            GuessedRightOutcome::Repaid { crossover_step, gain_ms_per_step, .. } if step < crossover_step => format!(
                "behind {} by {:.2} s, repaid at step {}. Even your correct setting is beaten by {gain_ms_per_step:.1} ms a step after that.",
                setting_name(arm),
                (-gap).max(0.0),
                crossover_step.ceil() as u64
            ),
            GuessedRightOutcome::Repaid { gain_ms_per_step, .. } => format!(
                "ahead of {} by {gap:.2} s, gaining {gain_ms_per_step:.1} ms every step, on a plan neither setting of the switch can express.",
                setting_name(arm)
            ),
        },
    }
}

fn draw_across_workloads(
    ui: &mut Ui,
    state: &GuessedLaneState,
    rates: &MeasuredRates,
    inner: f32,
) {
    /// The run length the wrong-hand lane's comparison is quoted at. It matches the
    /// project's own branch 2 table, which is reported at N=1200, so the figures here
    /// are comparable with the record rather than with a length chosen for this page.
    const QUOTED_STEPS: f64 = 1200.0;

    // Bounded, not free-running. A letter-spaced run cannot wrap, so the wrong-hand
    // lane's longer heading would paint straight over the card's edge in a narrow
    // column. The height gate above happens to keep this block off screen at the floor
    // size today, which is a coincidence of two independent numbers rather than a
    // guarantee, and is not what should be holding a label inside its card.
    draw_letter_spaced_label_bounded(
        ui,
        match state.lane {
            GuessedLane::Right => "THE SAME FEE, EVERY WORKLOAD",
            GuessedLane::Wrong => "THE SAME GAP AT 1200 STEPS, EVERY WORKLOAD",
        },
        mono_bold(SIZE_MONO_TINY),
        DIM,
        em_spacing(SIZE_MONO_TINY, 0.14),
        inner,
    );
    ui.add_space(5.0);
    let row_h = ui.painter().fonts_mut(|f| f.row_height(&mono(SIZE_MONO_TINY))).max(11.0) + 2.0;
    for arch in &rates.architectures {
        let model = RaceModel::new(arch.clone());
        let arm = stock_arm_for(&model, state.lane);
        // Both arms of this match quote a signed distance in seconds, and they used to
        // do it at two different precisions three lines apart — `{:+.2}` on one lane
        // and `{:+.1}` on the other — so the same across-workloads table read
        // differently depending on which page you had opened. One formatter now.
        let value = match state.lane {
            GuessedLane::Right => signed_seconds(-model.selection_fee_seconds_vs(arm)),
            GuessedLane::Wrong => signed_seconds(gap_seconds(&model, arm, QUOTED_STEPS)),
        };
        let here = arch.key == state.arch_key;
        let (rect, _) = ui.allocate_exact_size(Vec2::new(inner, row_h), Sense::hover());
        let painter = ui.painter();
        painter.text(
            Pos2::new(rect.left(), rect.center().y),
            Align2::LEFT_CENTER,
            &arch.label,
            mono(SIZE_MONO_TINY),
            if here { TEXT } else { DIM },
        );
        painter.text(
            Pos2::new(rect.right(), rect.center().y),
            Align2::RIGHT_CENTER,
            value,
            mono(SIZE_MONO_TINY),
            if here { BLAZE } else { MUTED },
        );
    }
}

fn draw_rate_comparison(ui: &mut Ui, state: &GuessedLaneState, inner: f32) {
    let model = state.model();
    let guessed = state.stock_arm();
    ui.add_space(2.0);
    crate::components::draw_letter_spaced_label::draw_letter_spaced_label(
        ui,
        "MS PER STEP, MEASURED",
        mono_bold(SIZE_MONO_TINY),
        DIM,
        em_spacing(SIZE_MONO_TINY, 0.14),
    );
    ui.add_space(5.0);

    let rows = [
        (Arm::StockFull, "fusion on"),
        (Arm::StockNone, "fusion off"),
        (Arm::Blaze, "blaze settled"),
    ];
    let worst = rows
        .iter()
        .map(|(arm, _)| model.rate_ms(*arm))
        .fold(0.0f64, f64::max)
        .max(1e-9);
    let label_w = rows
        .iter()
        .map(|(_, name)| text_width(ui, name, mono(SIZE_MONO_TINY)))
        .fold(0.0f32, f32::max);
    let value_w = text_width(ui, "000.0", mono(SIZE_MONO_TINY)) + 4.0;
    let bar_w = (inner - label_w - value_w - 14.0).max(24.0);
    let row_h = ui.painter().fonts_mut(|f| f.row_height(&mono(SIZE_MONO_TINY))).max(11.0) + 3.0;

    for (arm, name) in rows {
        let (rect, _) = ui.allocate_exact_size(Vec2::new(inner, row_h), Sense::hover());
        let painter = ui.painter();
        let is_guess = arm == guessed;
        let colour = if arm == Arm::Blaze { BLAZE } else { arm_colour(arm) };
        painter.text(
            Pos2::new(rect.left(), rect.center().y),
            Align2::LEFT_CENTER,
            name,
            mono(SIZE_MONO_TINY),
            if is_guess { TEXT } else { DIM },
        );
        let track = Rect::from_min_max(
            Pos2::new(rect.left() + label_w + 7.0, rect.center().y - 3.5),
            Pos2::new(rect.left() + label_w + 7.0 + bar_w, rect.center().y + 3.5),
        );
        painter.rect_filled(track, CornerRadius::same(CHIP_RADIUS), PANEL2);
        let filled = Rect::from_min_max(
            track.min,
            Pos2::new(
                track.left() + bar_w * (model.rate_ms(arm) / worst) as f32,
                track.bottom(),
            ),
        );
        painter.rect_filled(filled, CornerRadius::same(CHIP_RADIUS), colour);
        painter.text(
            Pos2::new(rect.right(), rect.center().y),
            Align2::RIGHT_CENTER,
            format!("{:.1}", model.rate_ms(arm)),
            mono(SIZE_MONO_TINY),
            if is_guess { TEXT } else { MUTED },
        );
    }
    ui.add_space(3.0);
    ui.label(
        egui::RichText::new(format!(
            "lower is faster {GLYPH_SEP} your guess is {}",
            short_arm_name(guessed)
        ))
        .font(mono(SIZE_MONO_TINY))
        .color(DIM),
    );
}

fn live_readout(model: &RaceModel, arm: Arm, step: f64) -> String {
    format!(
        "step {}  {GLYPH_SEP}  gap {:+.2} s  {GLYPH_SEP}  simulated from rates measured on {}",
        step.floor() as u64,
        gap_seconds(model, arm, step),
        model.architecture().shape.split(GLYPH_SEP).next().unwrap_or("").trim(),
    )
}


// ── transport ───────────────────────────────────────────────────────────────────

fn draw_controls(ui: &mut Ui, state: &mut GuessedLaneState, width: f32) {
    ui.allocate_ui_with_layout(
        Vec2::new(width, CONTROLS_HEIGHT),
        Layout::left_to_right(Align::Center),
        |ui: &mut Ui| {
            // The shared transport. Both guessed lanes gain `12x` with it, which the
            // experiment designer already had and these three pages did not.
            if draw_transport(ui, &mut state.race.playing, &mut state.race.speed) {
                state.race.restart();
            }
            ui.add_space(12.0);
            // The verdict sentence is genuinely long and genuinely variable, so it is
            // given the width that is actually left rather than being allowed to
            // decide the row's width for itself.
            let left = ui.available_width().max(60.0);
            ui.allocate_ui_with_layout(
                Vec2::new(left, CONTROLS_HEIGHT),
                Layout::top_down(Align::LEFT),
                |ui: &mut Ui| {
                    ui.set_width(left);
                    ui.add(
                        egui::Label::new(
                            egui::RichText::new(lane_verdict(state))
                                .font(mono(SIZE_MONO_TINY))
                                .color(MUTED),
                        )
                        .truncate(),
                    );
                },
            );
        },
    );
}

#[cfg(test)]
mod tests {

    /// The settled footer sentence, tested at the pure-function level with the step
    /// FORCED past the settle point. The rendered-page variant of this assertion
    /// lives in the layout instrument and can only reach the warm-up phase, because
    /// the harness advances a few frames of app time; this is the half it cannot
    /// reach. Together they cover both phases of the phase gate.
    #[test]
    fn the_settled_guessed_right_footer_matches_its_workloads_own_outcome() {
        let rates = crate::model::load_measured_rates::MeasuredRates::load_embedded();
        // The default opens on the overtaking workload now, so far past the
        // crossover the footer reports Blaze ahead on a plan the switch cannot
        // express.
        let mut state = crate::pages::render_guessed_right_page::initial_state(&rates);
        state.race.step = 500_000.0;
        let verdict = lane_verdict(&state);
        assert!(
            verdict.contains("neither setting of the switch can express"),
            "settled default footer was: {verdict}"
        );
        // And a fee-forever workload, reached through the picker exactly as a
        // viewer would, still names the fee as the whole of the loss.
        let fee_forever = rates
            .architectures
            .iter()
            .find(|a| {
                crate::model::simulate_race_from_measured_rates::RaceModel::new((*a).clone())
                    .crossover_step_vs_best_stock()
                    .is_none()
            })
            .expect("a fee-forever workload exists in the bundle");
        state.select_architecture(&rates, &fee_forever.key);
        state.race.step = state.model().architecture().blaze.settle_step as f64 + 200.0;
        let verdict = lane_verdict(&state);
        assert!(
            verdict.contains("selection fee and nothing else"),
            "settled fee-forever footer was: {verdict}"
        );
    }

    use super::*;
    use crate::model::derive_guessed_lane_setup::default_architecture_key;

    fn state(lane: GuessedLane) -> (MeasuredRates, GuessedLaneState) {
        let rates = MeasuredRates::load_embedded();
        let key = default_architecture_key(&rates, lane);
        let s = GuessedLaneState::new(lane, &rates, key);
        (rates, s)
    }

    #[test]
    fn a_lane_opens_on_the_derived_architecture_and_the_derived_stock_arm() {
        for lane in [GuessedLane::Right, GuessedLane::Wrong] {
            let (rates, s) = state(lane);
            assert_eq!(s.arch_key, default_architecture_key(&rates, lane));
            assert_eq!(s.stock_arm(), stock_arm_for(s.model(), lane));
            assert_ne!(s.stock_arm(), Arm::Blaze);
        }
    }

    #[test]
    fn the_picker_reaches_every_bundled_architecture_and_restarts_the_race() {
        let (rates, mut s) = state(GuessedLane::Right);
        s.race.step = 800.0;
        for key in rates.keys() {
            s.select_architecture(&rates, key);
            assert_eq!(s.arch_key, key);
            assert_eq!(s.model().architecture().key, key);
        }
        assert_eq!(s.race.step, 0.0, "changing workload must restart the clock");
    }

    #[test]
    fn selecting_an_unknown_architecture_leaves_the_lane_untouched() {
        let (rates, mut s) = state(GuessedLane::Wrong);
        let before = s.arch_key.clone();
        s.select_architecture(&rates, "not-an-architecture");
        assert_eq!(s.arch_key, before);
    }

    #[test]
    fn reselecting_the_current_workload_does_not_restart_the_race() {
        let (rates, mut s) = state(GuessedLane::Right);
        s.race.step = 640.0;
        let key = s.arch_key.clone();
        s.select_architecture(&rates, &key);
        assert_eq!(s.race.step, 640.0);
    }

    /// Every user-visible string this module can produce, on every lane and every
    /// architecture, in every planner phase. Two rules bind app copy and both are
    /// mechanical, so they are checked mechanically rather than by reading.
    #[test]
    fn no_copy_this_page_can_produce_carries_an_em_dash() {
        let rates = MeasuredRates::load_embedded();
        for lane in [GuessedLane::Right, GuessedLane::Wrong] {
            for key in rates.keys() {
                let mut s = GuessedLaneState::new(lane, &rates, key.to_string());
                for step in [0.0, 10.0, 60.0, 200.0, 900.0, 5000.0] {
                    s.race.step = step;
                    let arm = s.stock_arm();
                    let mut copy = vec![
                        headline(&s),
                        subhead(&s),
                        explanation_body(&s),
                        headline_figure(&s).0,
                        headline_figure(&s).1,
                        gap_projection_caption(&s, 600.0),
                        arm_description(&s, arm),
                        arm_description(&s, Arm::Blaze),
                        rate_caption(s.model(), Arm::Blaze, step),
                        live_readout(s.model(), arm, step),
                        gap_heading(&s).to_string(),
                        lane_verdict(&s),
                    ];
                    copy.extend(cases(&s).into_iter().map(|(_, badge, text)| {
                        format!("{badge} {text}")
                    }));
                    for line in copy {
                        assert!(
                            !line.contains('\u{2014}'),
                            "em dash in {key}/{lane:?}: {line:?}"
                        );
                        assert!(!line.is_empty());
                    }
                }
            }
        }
    }

    /// The right-hand lane's figure has to say "fee" on a fee-forever workload and
    /// "repaid" on one that crosses. Getting that fork wrong is the one way this page
    /// could tell an outright lie, so it is pinned per architecture.
    #[test]
    fn the_right_hand_lanes_headline_figure_matches_the_architectures_own_outcome() {
        let rates = MeasuredRates::load_embedded();
        for key in rates.keys() {
            let s = GuessedLaneState::new(GuessedLane::Right, &rates, key.to_string());
            let (_, caption, _) = headline_figure(&s);
            match guessed_right_outcome(s.model()) {
                GuessedRightOutcome::FeeForever { .. } => {
                    assert!(
                        !caption.contains("repaid"),
                        "{key} never repays its fee but the page says {caption:?}"
                    );
                }
                GuessedRightOutcome::Repaid { crossover_step, .. } => {
                    assert!(
                        caption.contains(&format!("{}", crossover_step.ceil() as u64)),
                        "{key} repays at {crossover_step} but the page says {caption:?}"
                    );
                }
            }
        }
    }
}
