//! The experiment designer: choose a shape, and watch the three arms race under it.
//!
//! **This is the interactive half of the research platform.** Every other page shows a
//! result somebody else chose. Here the reader picks the architecture and moves its
//! shape, and the three arms re-race under whatever they chose. It is deliverable only
//! because nothing real runs: three arms cannot train simultaneously on one machine, and
//! a shape nobody measured cannot be trained at all.
//!
//! **That is exactly why the honesty contract is the page's spine rather than a footnote.**
//! A page that will happily race any shape the reader dials in is a page that can quietly
//! present arithmetic as evidence. So the badge is attached to the shape itself, at the
//! top of the controls, restated on the race, and expanded into a full sentence naming
//! where the fusion-worth figure came from. `MEASURED` means the rates are the bundled
//! measurements replayed unchanged, which the reader can verify by moving a parameter and
//! moving it back. `ESTIMATE` means the rates are modelled, and the sentence beneath says
//! from what.
//!
//! `model_designer_shape` owns the model and every decision about what may be estimated
//! from what. This file owns only the drawing, the transport, and where the labels sit.
//!
//! **The race itself is not reimplemented here.** The designed shape becomes a synthetic
//! `Architecture`, which becomes a `RaceModel`, which is drawn by the same two chart
//! modules the headline lane draws. A second simulator would be a second set of numbers
//! to keep in agreement with the first.

use crate::theme::design_tokens::{
    BLAZE, CARD_RADIUS, DIM, GLYPH_SEP, HAIRLINE, HAIRLINE_BRIGHT, MUTED, PAGE_MAX_WIDTH, PANEL2,
    TEXT, body, card, display, display_medium, mono, mono_bold,
};
use crate::components::draw_badge::{BadgeTone, draw_badge};
use crate::components::draw_button::{ButtonKind, draw_button};
use crate::charts::draw_cumulative_race_chart::{self, arm_colour, forecast_horizon};
use crate::components::draw_letter_spaced_label::{draw_letter_spaced_label, em_spacing};
use crate::components::layout_prose::{column, paragraph, wrapped};
use crate::components::draw_transport::draw_transport;
use crate::charts::draw_step_latency_chart;
use crate::model::format_measurements::{clock_seconds, milliseconds_per_step};
use crate::model::load_measured_rates::MeasuredRates;
use crate::model::model_designer_shape::{
    ChosenShape, DesignedExperiment, ParameterSpec, Provenance, design, parameters, trim_number,
};
use crate::model::simulate_race_from_measured_rates::{Arm, RaceModel};
use egui::{CornerRadius, Sense, Stroke, Ui, Vec2};

const COLUMN_GAP: f32 = 18.0;

/// Below this content width the controls and the race stack instead of sitting side by
/// side. At 1080pt with the rail expanded the content column is 764pt, and the controls
/// alone want about 320pt before a parameter row starts wrapping its own stepper.
const STACK_BELOW: f32 = 860.0;

/// The space a chart's own title needs above its plot area.
const TITLE_HEADROOM: f32 = 14.0;


/// Everything the designer keeps between frames.
pub struct DesignerState {
    pub shape: ChosenShape,
    pub playing: bool,
    pub speed: f64,
    pub step: f64,
    /// Rebuilt whenever the shape changes rather than every frame, because the model is
    /// pure and the race reads it many times per frame.
    model: RaceModel,
    designed: DesignedExperiment,
}

impl DesignerState {
    pub fn new(rates: &MeasuredRates) -> Self {
        // Opens on the residual MLP rather than on attention, deliberately. The MLP is
        // the architecture whose category flips on a single number, so the page opens on
        // its own strongest demonstration: press the width chip twice and the verdict
        // reverses.
        let key = if rates.architecture("mlp1025").is_some() {
            "mlp1025"
        } else {
            rates.keys().first().copied().unwrap_or("attention")
        };
        let shape = ChosenShape::base_for(key);
        let designed = design(rates, &shape).expect("the bundled architecture designs");
        Self {
            model: RaceModel::new(designed.architecture.clone()),
            designed,
            shape,
            playing: true,
            speed: 5.0,
            step: 0.0,
        }
    }

    /// Rebuilds the race after any change to the shape, and restarts it. A shape change
    /// mid-race would leave the clocks reading time accumulated under different rates,
    /// which is a number that means nothing.
    fn rebuild(&mut self, rates: &MeasuredRates) {
        if let Some(designed) = design(rates, &self.shape) {
            self.model = RaceModel::new(designed.architecture.clone());
            self.designed = designed;
        }
        self.step = 0.0;
    }

    pub fn restart(&mut self) {
        self.step = 0.0;
    }

    /// Advances the simulated clock by real elapsed seconds, on the same mapping the
    /// headline lane uses: at 1x, one second of wall clock buys one second of simulated
    /// training on the framework's own plan.
    pub fn advance(&mut self, dt_seconds: f64) {
        if !self.playing {
            return;
        }
        let reference = self.model.architecture().stock_full_ms / 1000.0;
        let dt = dt_seconds.clamp(0.0, 0.25);
        self.step += dt * self.speed / reference;
    }

    pub fn designed(&self) -> &DesignedExperiment {
        &self.designed
    }

    #[allow(dead_code, reason = "read by this module's own race and transport tests")]
    pub fn model(&self) -> &RaceModel {
        &self.model
    }
}

pub fn render(ui: &mut Ui, state: &mut DesignerState, rates: &MeasuredRates, reduced_motion: bool) {
    // The page drives its own clock, exactly as the headline lane does: the shell owns
    // the frame, a page owns whatever it is simulating inside it.
    let dt = ui.input(|i| i.stable_dt).min(0.25) as f64;
    state.advance(dt);
    // Architecture or shape changes ease the page in rather than snapping every
    // readout at once - the same change-fade every state switch in the app uses.
    let change_fade = crate::components::fade_content_on_change::changed_fade(
        ui,
        "designer-shape",
        &format!("{:?}", state.shape),
        reduced_motion,
    );
    ui.multiply_opacity(change_fade);
    if reduced_motion {
        // Stilled rather than frozen. Skipping the repaint entirely stops the race and
        // leaves an app that only advances when the pointer happens to move, which is
        // the trap the lane already walked into.
        ui.ctx().request_repaint_after(std::time::Duration::from_millis(200));
    } else {
        ui.ctx().request_repaint();
    }
    let scroll_out = egui::ScrollArea::vertical()
        .auto_shrink([false, false])
        .id_salt("experiment-designer-page")
        .show(ui, |ui| {
            let available = ui.available_width();
            let width = PAGE_MAX_WIDTH.min(available - 12.0).max(320.0);
            let side_margin = ((available - width) * 0.5).max(6.0);

            ui.add_space(34.0);
            ui.horizontal_top(|ui| {
                ui.add_space(side_margin);
                ui.vertical(|ui| {
                    ui.set_width(width);
                    draw_header(ui, width);
                    ui.add_space(24.0);
                    if width < STACK_BELOW {
                        draw_controls(ui, state, rates, width);
                        ui.add_space(COLUMN_GAP);
                        draw_race(ui, state, width);
                    } else {
                        let controls_width = (width * 0.34).clamp(300.0, 400.0);
                        let race_width = width - COLUMN_GAP - controls_width;
                        ui.horizontal_top(|ui| {
                            ui.spacing_mut().item_spacing.x = 0.0;
                            column(ui, controls_width, |ui| {
                                draw_controls(ui, state, rates, controls_width)
                            });
                            ui.add_space(COLUMN_GAP);
                            column(ui, race_width, |ui| draw_race(ui, state, race_width));
                        });
                    }
                    ui.add_space(24.0);
                    draw_model_note(ui, state, width);
                    ui.add_space(56.0);
                });
            });
        });
    crate::components::draw_scroll_edge_fades::fade_scroll_edges(ui, &scroll_out, crate::components::draw_scroll_edge_fades::PAGE_FADE);
}

fn draw_header(ui: &mut Ui, width: f32) {
    draw_letter_spaced_label(ui, "DESIGN YOUR OWN", mono(11.5), BLAZE, em_spacing(11.5, 0.22));
    ui.add_space(12.0);
    ui.label(
        egui::RichText::new("Pick a shape, and watch the three arms race under it")
            .font(display(28.0))
            .color(TEXT),
    );
    ui.add_space(12.0);
    paragraph(
        ui,
        width.min(860.0),
        "Nothing here runs on a GPU, which is the only reason three arms can race at once, at \
         twenty-five times speed, on a shape nobody has ever trained. Every rate is either a \
         measurement replayed unchanged or a number modelled from one, and each figure says \
         which of the two it is.",
        body(15.0),
        MUTED,
    );
}

// ── the controls ─────────────────────────────────────────────────────────────────

fn draw_controls(ui: &mut Ui, state: &mut DesignerState, rates: &MeasuredRates, width: f32) {
    let mut changed = false;
    card().show(ui, |ui| {
        let inner = width - 32.0;
        ui.set_width(inner);

        draw_letter_spaced_label(
            ui,
            "ARCHITECTURE",
            mono_bold(10.0),
            DIM,
            em_spacing(10.0, 0.14),
        );
        ui.add_space(8.0);
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(6.0, 6.0);
            for arch in &rates.architectures {
                let selected = state.shape.architecture == arch.key;
                let kind = if selected {
                    ButtonKind::Primary
                } else {
                    ButtonKind::Compact
                };
                let response = draw_button(ui, &arch.label, kind).on_hover_text(
                    egui::RichText::new(format!(
                        "Measured at {}.\nFusing everything is worth {:+.1}% there.",
                        arch.shape, arch.fusion_worth_pct
                    ))
                    .font(body(12.5))
                    .color(TEXT),
                );
                if response.clicked() && !selected {
                    state.shape = ChosenShape::base_for(&arch.key);
                    changed = true;
                }
            }
        });

        ui.add_space(18.0);
        draw_letter_spaced_label(ui, "SHAPE", mono_bold(10.0), DIM, em_spacing(10.0, 0.14));
        ui.add_space(4.0);
        let specs = parameters(&state.shape.architecture);
        for (index, spec) in specs.iter().enumerate() {
            ui.add_space(10.0);
            if parameter_row(ui, inner, spec, &mut state.shape.values[index]) {
                changed = true;
            }
        }

        ui.add_space(18.0);
        draw_letter_spaced_label(ui, "TRANSPORT", mono_bold(10.0), DIM, em_spacing(10.0, 0.14));
        ui.add_space(8.0);
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(8.0, 6.0);
            // This page kept the app's full four speeds and drew restart *between* play
            // and the speed selector, which put the destructive control between the two
            // that get adjusted constantly. The shared transport carries this page's
            // speed list to every other page and takes this page's control order from
            // the two lanes.
            if draw_transport(ui, &mut state.playing, &mut state.speed) {
                state.restart();
            }
        });

        ui.add_space(16.0);
        draw_provenance_block(ui, inner, state.designed());
    });

    if changed {
        state.rebuild(rates);
    }
}

/// One parameter: a label, a stepper, and the values the sweep actually measured.
///
/// The measured-point chips are the page's own teaching device. On the residual MLP they
/// are 1024, 1025, 1026, 1032 and 2049, and pressing two of them in sequence reverses the
/// verdict, which is the whole finding rendered as two clicks.
fn parameter_row(ui: &mut Ui, width: f32, spec: &ParameterSpec, value: &mut f64) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing = Vec2::new(6.0, 4.0);
        let name = ui.label(
            egui::RichText::new(spec.label)
                .font(mono(11.5))
                .color(if spec.is_swept_axis { BLAZE } else { MUTED }),
        );
        name.on_hover_text(egui::RichText::new(spec.hint).font(body(12.5)).color(TEXT));

        // An ASCII hyphen, not U+2212 MINUS SIGN. The typographically correct character
        // is absent from all five bundled faces and draws as an empty box; the crate's
        // own glyph guard caught it, and a capture of the page did not, because the
        // fallback looked close enough to a dash to read as one.
        if draw_button(ui, "-", ButtonKind::Compact).clicked() {
            *value = (*value - spec.step).max(spec.min);
            changed = true;
        }
        ui.label(
            egui::RichText::new(trim_number(*value))
                .font(mono_bold(14.0))
                .color(TEXT),
        );
        if draw_button(ui, "+", ButtonKind::Compact).clicked() {
            *value = (*value + spec.step).min(spec.max);
            changed = true;
        }
        ui.label(
            egui::RichText::new(format!(
                "{} to {}",
                trim_number(spec.min),
                trim_number(spec.max)
            ))
            .font(mono(9.5))
            .color(DIM),
        );
    });
    // A drag surface for coarse travel. The steppers alone needed up to 1100
    // clicks to cross the mlp width range — on the one page whose premise is
    // that the reader explores freely. Fine adjustment stays on - and +; the
    // measured points are drawn as ticks so the measured cells stay visually
    // privileged, and dragging off one is already honestly labelled by the
    // ESTIMATE badge, so nothing about the honesty contract moves.
    {
        ui.add_space(4.0);
        let (response, painter) =
            ui.allocate_painter(Vec2::new(width.min(340.0), 16.0), egui::Sense::click_and_drag());
        let rect = response.rect;
        let track = egui::Rect::from_min_size(
            egui::pos2(rect.left(), rect.center().y - 2.0),
            Vec2::new(rect.width(), 4.0),
        );
        painter.rect_filled(track, egui::CornerRadius::same(2), crate::theme::design_tokens::PANEL2);
        for point in spec.measured_points {
            let t = ((point - spec.min) / (spec.max - spec.min).max(1e-9)) as f32;
            let x = track.left() + track.width() * t.clamp(0.0, 1.0);
            painter.line_segment(
                [egui::pos2(x, track.top() - 3.0), egui::pos2(x, track.bottom() + 3.0)],
                egui::Stroke::new(1.0, crate::theme::design_tokens::HAIRLINE_BRIGHT),
            );
        }
        let t = ((*value - spec.min) / (spec.max - spec.min).max(1e-9)) as f32;
        let knob_x = track.left() + track.width() * t.clamp(0.0, 1.0);
        painter.circle_filled(egui::pos2(knob_x, track.center().y), 5.0, BLAZE);
        if response.dragged() || response.clicked() {
            if let Some(pointer) = response.interact_pointer_pos() {
                let raw = spec.min
                    + ((pointer.x - track.left()) / track.width()).clamp(0.0, 1.0) as f64
                        * (spec.max - spec.min);
                let stepped = ((raw / spec.step).round() * spec.step).clamp(spec.min, spec.max);
                if (stepped - *value).abs() > f64::EPSILON {
                    *value = stepped;
                    changed = true;
                }
            }
        }
    }
    if spec.measured_points.len() > 1 {
        ui.add_space(4.0);
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(5.0, 4.0);
            ui.label(
                egui::RichText::new("measured")
                    .font(mono(9.5))
                    .color(DIM),
            );
            for point in spec.measured_points {
                let selected = (*point - *value).abs() < 1e-9;
                let tone = if selected {
                    BadgeTone::Blaze
                } else {
                    BadgeTone::Neutral
                };
                let response = draw_badge(ui, &trim_number(*point), tone).on_hover_text(
                    egui::RichText::new(format!(
                        "Jump to {} {}, a value the sweep actually measured.",
                        spec.label,
                        trim_number(*point)
                    ))
                    .font(body(12.5))
                    .color(TEXT),
                );
                if response.clicked() {
                    *value = *point;
                    changed = true;
                }
            }
        });
    }
    let _ = width;
    changed
}

/// The badge, and the sentence that makes it mean something.
fn draw_provenance_block(ui: &mut Ui, width: f32, designed: &DesignedExperiment) {
    let measured = designed.provenance.is_measured();
    let colour = if measured { BLAZE } else { MUTED };
    let (response, painter) = ui.allocate_painter(Vec2::new(width, 1.0), Sense::hover());
    painter.line_segment(
        [response.rect.left_top(), response.rect.right_top()],
        Stroke::new(1.0, HAIRLINE),
    );
    ui.add_space(12.0);
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = Vec2::new(6.0, 4.0);
        draw_badge(
            ui,
            designed.provenance.badge(),
            if measured {
                BadgeTone::Blaze
            } else {
                BadgeTone::Neutral
            },
        );
        if !measured {
            draw_badge(ui, "INTERPOLATED", BadgeTone::Neutral);
        }
    });
    ui.add_space(8.0);
    wrapped(
        ui,
        width,
        &designed.provenance.sentence(&designed.base_shape),
        body(12.0),
        if measured { MUTED } else { colour },
    );
}

// ── the race ─────────────────────────────────────────────────────────────────────

fn draw_race(ui: &mut Ui, state: &mut DesignerState, width: f32) {
    let step = state.step;
    let designed = state.designed.clone();
    let model = &state.model;

    card().show(ui, |ui| {
        let inner = width - 32.0;
        ui.set_width(inner);
        ui.horizontal(|ui| {
            ui.label(
                egui::RichText::new(designed.shape.describe())
                    .font(mono(11.5))
                    .color(TEXT),
            );
            draw_badge(
                ui,
                designed.provenance.badge(),
                if designed.provenance.is_measured() {
                    BadgeTone::Blaze
                } else {
                    BadgeTone::Neutral
                },
            )
            .on_hover_text(
                egui::RichText::new(designed.provenance.sentence(&designed.base_shape))
                    .font(body(12.5))
                    .color(TEXT),
            );
        });
        ui.add_space(4.0);
        ui.label(
            egui::RichText::new(format!(
                "step {}  {GLYPH_SEP}  fusion worth {:+.2}%  {GLYPH_SEP}  the planner settles on {}",
                step.floor() as u64,
                designed.fusion_worth_pct,
                designed.decision()
            ))
            .font(mono(10.5))
            .color(DIM),
        );

        ui.add_space(12.0);
        draw_arm_columns(ui, inner, model, step);

        ui.add_space(14.0);
        let horizon = forecast_horizon(model, step);
        let chart_height = 168.0;
        // No header of this page's own. Both chart modules paint their own title inside
        // the rectangle they are handed, and a second one drawn above them landed on the
        // same baseline: the first capture of this page read "MILLISECONDS PER STEP"
        // twice, once in each size.
        //
        // TITLE_HEADROOM exists because a chart's title is drawn at the very top of the
        // rect it is given, where the top axis label is also drawn. Handing over the
        // whole allocation put the two on the same line and clipped the title against
        // the card's own edge. Allocating the headroom and then drawing into the rect
        // below it gives the chart the space it assumes it has.
        let (response, painter) =
            ui.allocate_painter(Vec2::new(inner, chart_height + TITLE_HEADROOM), Sense::hover());
        // The pointer is handed through so this page's charts read out under the cursor
        // exactly as the headline lane's do. Passing None would have compiled and left
        // the designer with the only two charts in the app that do not respond.
        draw_cumulative_race_chart::draw(
            &painter,
            plot_area(response.rect),
            model,
            step,
            response.hover_pos(),
        );
        response.on_hover_text(
            egui::RichText::new(
                "Seconds of training against steps taken. The solid part is the run as drawn; the \
                 dashed part is the exact model running ahead of it.",
            )
            .font(body(12.5))
            .color(TEXT),
        );

        ui.add_space(10.0);
        let (response, painter) =
            ui.allocate_painter(Vec2::new(inner, chart_height + TITLE_HEADROOM), Sense::hover());
        draw_step_latency_chart::draw(
            &painter,
            plot_area(response.rect),
            model,
            step,
            horizon,
            response.hover_pos(),
        );
        response.on_hover_text(
            egui::RichText::new(
                "What one step costs on each arm. The adaptive arm's own step drops when the \
                 planner commits, which is the only view where that reads as a step rather than \
                 a change of slope.",
            )
            .font(body(12.5))
            .color(TEXT),
        );
    });
}

/// Three compact arm readouts: the clock, the rate, and who is ahead.
fn draw_arm_columns(ui: &mut Ui, width: f32, model: &RaceModel, step: f64) {
    let gap = 10.0;
    let column_width = (width - gap * 2.0) / 3.0;
    let leader = model.leader(step);
    ui.horizontal_top(|ui| {
        ui.spacing_mut().item_spacing.x = 0.0;
        for (index, arm) in Arm::ALL.iter().enumerate() {
            if index > 0 {
                ui.add_space(gap);
            }
            column(ui, column_width, |ui| {
                arm_readout(ui, column_width, model, *arm, step, leader == *arm)
            });
        }
    });
}

fn arm_readout(
    ui: &mut Ui,
    width: f32,
    model: &RaceModel,
    arm: Arm,
    step: f64,
    leading: bool,
) {
    let colour = arm_colour(arm);
    let seconds = model.noisy_cumulative_seconds(arm, step);
    let rate = model.step_ms(arm, step);
    let (response, painter) = ui.allocate_painter(Vec2::new(width, 62.0), Sense::hover());
    let rect = response.rect;
    painter.rect_filled(rect, CornerRadius::same(CARD_RADIUS), PANEL2);
    if leading {
        painter.rect_stroke(
            rect,
            CornerRadius::same(CARD_RADIUS),
            Stroke::new(1.0, colour.linear_multiply(0.7)),
            egui::StrokeKind::Inside,
        );
    }
    painter.text(
        egui::pos2(rect.left() + 10.0, rect.top() + 12.0),
        egui::Align2::LEFT_CENTER,
        arm.badge(),
        mono_bold(9.0),
        colour,
    );
    painter.text(
        egui::pos2(rect.left() + 10.0, rect.top() + 33.0),
        egui::Align2::LEFT_CENTER,
        // This was the only figure in the app rendered as `0.39s` with no space before
        // the unit, and it is a live clock rather than a quoted figure, so it takes the
        // fixed-width policy that stops digits shifting as it counts.
        clock_seconds(seconds),
        display_medium(19.0),
        TEXT,
    );
    painter.text(
        egui::pos2(rect.left() + 10.0, rect.bottom() - 12.0),
        egui::Align2::LEFT_CENTER,
        milliseconds_per_step(rate),
        mono(9.5),
        DIM,
    );
    response.on_hover_text(
        egui::RichText::new(format!(
            "{}\n{seconds:.3} seconds of training after {} steps, at {rate:.3} ms a step.",
            arm.title(),
            step.floor() as u64
        ))
        .font(body(12.5))
        .color(TEXT),
    );
}

// ── the model note ───────────────────────────────────────────────────────────────

/// What the page is actually doing, said in full rather than left to the badge.
fn draw_model_note(ui: &mut Ui, state: &DesignerState, width: f32) {
    let designed = state.designed();
    draw_letter_spaced_label(
        ui,
        "WHAT IS BEING MODELLED, AND WHAT IS NOT",
        mono(11.0),
        BLAZE,
        em_spacing(11.0, 0.22),
    );
    ui.add_space(12.0);
    card().show(ui, |ui| {
        let inner = width - 32.0;
        ui.set_width(inner);
        let rows: [(&str, String); 4] = [
            (
                "work scale",
                format!(
                    "{:.3}x the work of {}, from an arithmetic cost proxy for this architecture.",
                    designed.work_scale, designed.base_shape
                ),
            ),
            (
                "fusion worth",
                format!(
                    "{:+.2}% at this shape. {}",
                    designed.fusion_worth_pct,
                    match &designed.provenance {
                        Provenance::Measured => "Measured directly.".to_string(),
                        Provenance::Estimate(source) => {
                            let mut s = source.sentence();
                            if let Some(first) = s.get_mut(0..1) {
                                first.make_ascii_uppercase();
                            }
                            s
                        }
                    }
                ),
            ),
            (
                "selection fee",
                format!(
                    "The planner warms until step {}, samples candidates, and commits at step {}. \
                     Those step counts carry across from the measured run, so the fee in seconds \
                     moves with the step cost on its own.",
                    designed.architecture.blaze.warm_end_step, designed.architecture.blaze.settle_step
                ),
            ),
            (
                "settled plan",
                if designed.provenance.is_measured() {
                    format!(
                        "{}, which is what the planner actually chose on this shape.",
                        designed.decision()
                    )
                } else {
                    format!(
                        "{}, modelled as the better of the two endpoints. An intermediate plan is \
                         only claimed where one was measured to win, and nothing was measured here.",
                        designed.decision()
                    )
                },
            ),
        ];
        for (index, (name, text)) in rows.iter().enumerate() {
            if index > 0 {
                ui.add_space(10.0);
            }
            ui.label(
                egui::RichText::new(name.to_uppercase())
                    .font(mono_bold(9.5))
                    .color(DIM),
            );
            ui.add_space(3.0);
            wrapped(ui, inner, text, body(12.5), MUTED);
        }
        ui.add_space(14.0);
        let (response, painter) = ui.allocate_painter(Vec2::new(inner, 1.0), Sense::hover());
        painter.line_segment(
            [response.rect.left_top(), response.rect.right_top()],
            Stroke::new(1.0, HAIRLINE_BRIGHT),
        );
        ui.add_space(12.0);
        wrapped(
            ui,
            inner,
            "Two things are never modelled. Blaze's settled rate can never be worse than the best \
             stock rate, because the framework's own plan is always one of the candidates it \
             measures, so the worst case is a tie on rate and the only thing Blaze can lose is its \
             fee. And loss and accuracy are the same on all three arms at every step, because \
             fusion changes how long a step takes and never what it computes.",
            body(12.0),
            DIM,
        );
    });
}

// ── shared drawing ───────────────────────────────────────────────────────────────

/// The part of an allocation a chart actually plots into, once its title has its room.
fn plot_area(rect: egui::Rect) -> egui::Rect {
    egui::Rect::from_min_max(
        egui::pos2(rect.left(), rect.top() + TITLE_HEADROOM),
        rect.right_bottom(),
    )
}




#[cfg(test)]
mod tests {
    use super::*;

    fn rates() -> MeasuredRates {
        MeasuredRates::load_embedded()
    }

    #[test]
    fn the_designer_opens_on_a_measured_shape() {
        let state = DesignerState::new(&rates());
        assert!(
            state.designed().provenance.is_measured(),
            "the designer must open on a shape whose rates are the measured ones"
        );
        assert_eq!(state.designed().provenance.badge(), "MEASURED");
    }

    /// It opens on the architecture whose category flips on a single number, because
    /// that is the page's own strongest demonstration.
    #[test]
    fn the_designer_opens_on_the_architecture_that_flips() {
        let state = DesignerState::new(&rates());
        assert_eq!(state.shape.architecture, "mlp1025");
        let width = parameters("mlp1025")
            .iter()
            .find(|p| p.key == "width")
            .expect("the residual MLP has a width");
        assert!(width.is_swept_axis);
        assert!(width.measured_points.len() >= 4);
    }

    #[test]
    fn changing_the_shape_rebuilds_the_race_and_restarts_the_clock() {
        let rates = rates();
        let mut state = DesignerState::new(&rates);
        state.advance(1.0);
        assert!(state.step > 0.0);
        let before = state.model().architecture().stock_full_ms;

        let width = parameters("mlp1025").iter().position(|p| p.key == "width").unwrap();
        state.shape.values[width] = 1024.0;
        state.rebuild(&rates);

        assert_eq!(state.step, 0.0, "a shape change has to restart the clock");
        assert!(!state.designed().provenance.is_measured());
        assert!(
            (state.model().architecture().stock_full_ms - before).abs() > 1e-6,
            "the race did not actually change"
        );
    }

    /// The two clicks that are the whole page: 1025 to 1024 reverses the verdict.
    #[test]
    fn two_presses_on_the_width_chips_reverse_the_verdict() {
        let rates = rates();
        let mut state = DesignerState::new(&rates);
        let width = parameters("mlp1025").iter().position(|p| p.key == "width").unwrap();

        assert_eq!(state.designed().decision(), "no fusion");
        state.shape.values[width] = 1024.0;
        state.rebuild(&rates);
        assert_eq!(state.designed().decision(), "kept full fusion");
        state.shape.values[width] = 1025.0;
        state.rebuild(&rates);
        assert_eq!(state.designed().decision(), "no fusion");
    }

    /// Every architecture in the bundle is selectable and races without panicking.
    #[test]
    fn every_bundled_architecture_can_be_chosen_and_raced() {
        let rates = rates();
        for arch in &rates.architectures {
            let mut state = DesignerState::new(&rates);
            state.shape = ChosenShape::base_for(&arch.key);
            state.rebuild(&rates);
            assert!(state.designed().provenance.is_measured(), "{}", arch.key);
            state.advance(0.2);
            for arm in Arm::ALL {
                assert!(
                    state.model().cumulative_seconds(arm, state.step).is_finite(),
                    "{} produced a non-finite clock on {:?}",
                    arch.key,
                    arm
                );
            }
        }
    }

    /// Pausing genuinely stops the clock rather than only the animation.
    #[test]
    fn pausing_stops_the_clock() {
        let rates = rates();
        let mut state = DesignerState::new(&rates);
        state.advance(0.2);
        let at_pause = state.step;
        state.playing = false;
        state.advance(0.2);
        assert_eq!(state.step, at_pause);
        state.playing = true;
        state.advance(0.2);
        assert!(state.step > at_pause);
    }

    /// The speed selector's options are the ones the transport offers, and the default
    /// is one of them. A default outside the list draws a selector with nothing lit.
    #[test]
    fn the_default_speed_is_one_of_the_offered_speeds() {
        // Reads the shared list now rather than this page's own copy, which is what
        // makes it a real check: the page kept the only four-speed list in the app, so
        // asserting against a local constant could only ever confirm the page agreed
        // with itself.
        use crate::components::draw_transport::SPEEDS;
        let state = DesignerState::new(&rates());
        assert!(SPEEDS.iter().any(|(value, _)| *value == state.speed));
    }

    /// A shape one step off the base has to say ESTIMATE everywhere it says anything,
    /// which is the page's whole contract.
    #[test]
    fn an_estimated_shape_says_so_in_its_badge_and_in_its_sentence() {
        let rates = rates();
        let mut state = DesignerState::new(&rates);
        let width = parameters("mlp1025").iter().position(|p| p.key == "width").unwrap();
        state.shape.values[width] = 1030.0;
        state.rebuild(&rates);
        let designed = state.designed();
        assert_eq!(designed.provenance.badge(), "ESTIMATE");
        let sentence = designed.provenance.sentence(&designed.base_shape);
        assert!(sentence.contains("never run"));
        assert!(sentence.contains("modelled"));
        assert!(!sentence.contains('\u{2014}'));
    }
}
