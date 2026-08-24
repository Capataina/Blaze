//! The main chart: cumulative training time for all three arms, with the model
//! extended forward as a dashed forecast and the crossover marked before the solid
//! lines reach it.
//!
//! Drawing the prediction first and letting the live lines arrive at it is the whole
//! point of the animation, and it is the project's own method rendered: derive the
//! crossing from the arithmetic, then watch it happen. So the x-domain always keeps
//! the crossover on screen, even at step 10.
//!
//! **The solid lines are jagged and the dashed ones are not, deliberately.** A real
//! training step does not cost the same milliseconds twice, so a cumulative curve
//! drawn straight is claiming an identical slope at every point, which is exactly
//! what reads as fake. The solid lines therefore plot
//! [`noisy_cumulative_seconds`](RaceModel::noisy_cumulative_seconds), which wanders
//! inside each arm's measured band. The dashed forecast plots the exact model,
//! because a forecast is arithmetic and has no business pretending to know which way
//! a future step will jump. Prediction smooth, reality jagged, in one picture: that
//! contrast is the chart's second argument, after the crossing itself.
//!
//! Everything a viewer could quote back stays exact. The crossover step, the fee, the
//! clocks and the verdict are all computed off the smooth model; only the shape of
//! the drawn line is decorated.

use crate::design_tokens::{BLAZE, DIM, FLAME_1, MUTED, STOCK_A, STOCK_B, TEXT, mono};
use crate::draw_chart_primitives::{
    dashed_polyline, draw_axis_frame, draw_x_tick, draw_y_tick, map_range, nice_tick_step,
};
use crate::simulate_race_from_measured_rates::{Arm, RaceModel};
use egui::{Align2, Painter, Pos2, Rect, Stroke, Vec2};

pub fn arm_colour(arm: Arm) -> egui::Color32 {
    match arm {
        Arm::StockFull => STOCK_A,
        Arm::StockNone => STOCK_B,
        Arm::Blaze => BLAZE,
    }
}

/// How far forward the chart looks, in steps.
///
/// It grows with the run so an endless race never runs off the right edge, and it is
/// held wide enough to keep the crossover visible from the first frame. The 600 floor
/// stops the first few steps being drawn at an absurd zoom.
pub fn forecast_horizon(model: &RaceModel, step: f64) -> f64 {
    let crossover = model.crossover_step_vs_best_stock().unwrap_or(0.0);
    (step * 1.25).max(crossover * 1.2).max(600.0)
}

pub fn draw(painter: &Painter, area: Rect, model: &RaceModel, step: f64) {
    // Room on the left for second labels and below for step labels.
    let plot = Rect::from_min_max(
        Pos2::new(area.left() + 46.0, area.top() + 8.0),
        Pos2::new(area.right() - 12.0, area.bottom() - 20.0),
    );
    if plot.width() < 40.0 || plot.height() < 30.0 {
        return;
    }

    let horizon = forecast_horizon(model, step);
    let y_max = Arm::ALL
        .iter()
        .map(|a| model.cumulative_seconds(*a, horizon))
        .fold(0.0f64, f64::max)
        * 1.06;

    let to_x = |s: f64| map_range(s, (0.0, horizon), (plot.left(), plot.right()));
    let to_y = |v: f64| map_range(v, (0.0, y_max), (plot.bottom(), plot.top()));

    // ── grid and axes ─────────────────────────────────────────────────────────
    // **How many ticks fit is a property of the plot, not a constant.** Asking for
    // four y ticks is a claim that the plot is tall enough to draw four labels without
    // them touching, and that claim failed the moment the bundled faces landed: at
    // 1080x720 with the rail open the chart is short enough that "0 s" and "10 s" were
    // drawn on top of each other. Deriving the count from the height actually available
    // and the label's own row height fixes it for any font and any window, rather than
    // re-tuning a literal until this one case passes.
    let label_row = painter.fonts_mut(|f| f.row_height(&mono(9.5)));
    let y_ticks = (plot.height() / (label_row * 2.2)).clamp(2.0, 4.0);
    let y_step = nice_tick_step(y_max, y_ticks as f64);
    let mut v = 0.0;
    while v <= y_max + y_step * 0.5 {
        draw_y_tick(painter, plot, to_y(v), &format!("{v:.0} s"), v > 0.0);
        v += y_step;
    }
    let x_step = nice_tick_step(horizon, 5.0);
    let mut s = 0.0;
    while s <= horizon + x_step * 0.5 {
        draw_x_tick(painter, plot, to_x(s), &format!("{s:.0}"));
        s += x_step;
    }
    draw_axis_frame(painter, plot);

    // ── the forecast, drawn before the lines arrive ───────────────────────────
    // Each dashed line is the arm's own model evaluated past the live head, not a
    // chord fitted through the origin: the honest thing to extend is the arithmetic
    // the app is already claiming.
    for arm in Arm::ALL {
        let colour = arm_colour(arm).gamma_multiply(0.55);
        let points = sample_series(
            model,
            arm,
            SeriesRequest { from: step, to: horizon, count: 64, exactness: Exactness::Model },
            &to_x,
            &to_y,
        );
        dashed_polyline(painter, &points, Stroke::new(1.4, colour), 5.0, 5.0);
    }

    // ── the crossover marker ──────────────────────────────────────────────────
    if let Some(n) = model.crossover_step_vs_best_stock() {
        let x = to_x(n);
        let y = to_y(model.cumulative_seconds(Arm::Blaze, n));
        painter.line_segment(
            [Pos2::new(x, plot.top()), Pos2::new(x, plot.bottom())],
            Stroke::new(1.0, egui::Color32::from_rgba_unmultiplied(0xFF, 0xD9, 0xA0, 0x33)),
        );
        let reached = step >= n;
        draw_diamond(painter, Pos2::new(x, y), 5.0, FLAME_1);
        painter.text(
            Pos2::new(x, y - 13.0),
            Align2::CENTER_BOTTOM,
            if reached {
                format!("crossover passed at step {}", n.ceil() as u64)
            } else {
                format!("crossover predicted, step {}", n.ceil() as u64)
            },
            mono(9.5),
            if reached { FLAME_1 } else { MUTED },
        );
    }

    // ── the live lines ────────────────────────────────────────────────────────
    // One sample per pixel column. The wobble lives in step space with a period of
    // tens of steps, so a fixed 64-point sample would alias it into whatever pattern
    // the horizon happened to beat against, and the jaggedness would change shape as
    // the run grew. Sampling at the resolution the line is actually drawn at cannot
    // alias: there is nothing between two adjacent pixels to miss.
    let resolution = (plot.width().ceil() as usize).clamp(64, 4096);
    for arm in Arm::ALL {
        let points = sample_series(
            model,
            arm,
            SeriesRequest {
                from: 0.0,
                to: step.min(horizon),
                count: resolution,
                exactness: Exactness::AsRun,
            },
            &to_x,
            &to_y,
        );
        if points.len() < 2 {
            continue;
        }
        let width = if arm == Arm::Blaze { 2.4 } else { 1.5 };
        painter.add(egui::Shape::line(points, Stroke::new(width, arm_colour(arm))));
    }

    // The live head, so the eye can find "now" without hunting. It sits on the drawn
    // line rather than on the exact one, or it would float off its own curve.
    if step > 0.0 && step <= horizon {
        for arm in Arm::ALL {
            let p = Pos2::new(to_x(step), to_y(model.noisy_cumulative_seconds(arm, step)));
            painter.circle_filled(p, if arm == Arm::Blaze { 3.0 } else { 2.0 }, arm_colour(arm));
        }
    }

    painter.text(
        plot.left_top() + Vec2::new(2.0, -2.0),
        Align2::LEFT_BOTTOM,
        "seconds of training spent",
        mono(9.5),
        DIM,
    );
    painter.text(
        plot.right_bottom() + Vec2::new(0.0, 16.0),
        Align2::RIGHT_TOP,
        "training steps",
        mono(9.5),
        DIM,
    );
    let _ = TEXT;
}

/// What to sample, as one value rather than four loose parameters. Bundled because
/// the four travel together and always have: a caller that wanted the as-run curve at
/// pixel resolution had to get two independent arguments right, in the correct order,
/// with nothing in the types to stop them being swapped.
struct SeriesRequest {
    from: f64,
    to: f64,
    /// How many points to evaluate. The exact curve is piecewise linear and needs
    /// almost none; the as-run curve needs one per pixel column.
    count: usize,
    exactness: Exactness,
}

/// Which of the two curves a series is drawing.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Exactness {
    /// The arithmetic: what the model says the arm costs. Used for forecasts, and for
    /// anything a viewer might read a number off.
    Model,
    /// The arithmetic plus the arm's own measured run-to-run wobble. Used for the
    /// portion of the line that has already happened.
    AsRun,
}

/// Samples one arm between two steps. The exact series is piecewise linear with at
/// most two knots, so a modest sample count is exact everywhere except at the knots,
/// and both knots are added explicitly so a corner is never rounded off by the
/// sampling grid. The as-run series is not piecewise linear and needs `count` set to
/// the drawing resolution instead; see the call site.
fn sample_series(
    model: &RaceModel,
    arm: Arm,
    request: SeriesRequest,
    to_x: &impl Fn(f64) -> f32,
    to_y: &impl Fn(f64) -> f32,
) -> Vec<Pos2> {
    let SeriesRequest { from, to, count, exactness } = request;
    if to <= from {
        return Vec::new();
    }
    let mut steps: Vec<f64> = Vec::with_capacity(count + 8);
    for i in 0..=count {
        steps.push(from + (to - from) * i as f64 / count as f64);
    }
    let b = &model.architecture().blaze;
    for knot in [b.warm_end_step as f64, b.settle_step as f64] {
        if knot > from && knot < to {
            steps.push(knot);
        }
    }
    steps.sort_by(|a, b| a.partial_cmp(b).unwrap());
    steps
        .into_iter()
        .map(|s| {
            let seconds = match exactness {
                Exactness::Model => model.cumulative_seconds(arm, s),
                Exactness::AsRun => model.noisy_cumulative_seconds(arm, s),
            };
            Pos2::new(to_x(s), to_y(seconds))
        })
        .collect()
}

pub fn draw_diamond(painter: &Painter, centre: Pos2, radius: f32, colour: egui::Color32) {
    painter.add(egui::Shape::convex_polygon(
        vec![
            centre + Vec2::new(0.0, -radius),
            centre + Vec2::new(radius, 0.0),
            centre + Vec2::new(0.0, radius),
            centre + Vec2::new(-radius, 0.0),
        ],
        colour,
        Stroke::NONE,
    ));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::load_measured_rates::MeasuredRates;

    fn model(key: &str) -> RaceModel {
        let r = MeasuredRates::load_embedded();
        RaceModel::new(r.architecture(key).unwrap().clone())
    }

    #[test]
    fn the_horizon_keeps_the_crossover_on_screen_from_the_very_first_step() {
        // The prediction has to be visible before the lines reach it, or the chart
        // stops making the argument it exists to make.
        let m = model("attention");
        let crossover = m.crossover_step_vs_best_stock().unwrap();
        for step in [0.0, 1.0, 10.0, 100.0, 671.0] {
            let h = forecast_horizon(&m, step);
            assert!(
                h > crossover,
                "at step {step} the horizon was {h}, which hides the crossover at {crossover}"
            );
        }
    }

    #[test]
    fn the_horizon_grows_without_limit_so_an_endless_run_never_overflows_the_axis() {
        let m = model("attention");
        let mut previous = 0.0;
        for step in [0.0, 600.0, 5_000.0, 250_000.0, 10_000_000.0] {
            let h = forecast_horizon(&m, step);
            assert!(h >= step, "at step {step} the horizon was only {h}");
            assert!(h >= previous, "the horizon shrank");
            previous = h;
        }
    }

    #[test]
    fn architectures_without_a_crossover_still_get_a_sane_horizon() {
        for key in ["mlp1025", "chain", "cnn"] {
            let m = model(key);
            let h = forecast_horizon(&m, 0.0);
            assert!(h.is_finite() && h >= 600.0, "{key} gave a horizon of {h}");
        }
    }

    #[test]
    fn a_sampled_series_includes_both_planner_knots_so_the_corners_stay_sharp() {
        let m = model("attention");
        let b = m.architecture().blaze.clone();
        let identity_x = |s: f64| s as f32;
        let identity_y = |v: f64| v as f32;
        let points = sample_series(
            &m,
            Arm::Blaze,
            SeriesRequest { from: 0.0, to: 1000.0, count: 64, exactness: Exactness::Model },
            &identity_x,
            &identity_y,
        );
        for knot in [b.warm_end_step as f32, b.settle_step as f32] {
            assert!(
                points.iter().any(|p| (p.x - knot).abs() < 1e-3),
                "the series skipped the knot at step {knot}, so the corner is rounded off"
            );
        }
        assert!(points.windows(2).all(|w| w[0].x <= w[1].x), "series is not sorted");
    }

    #[test]
    fn an_empty_or_reversed_range_produces_no_points_rather_than_panicking() {
        let m = model("attention");
        let f = |v: f64| v as f32;
        for exactness in [Exactness::Model, Exactness::AsRun] {
            let empty = SeriesRequest { from: 0.0, to: 0.0, count: 64, exactness };
            let reversed = SeriesRequest { from: 100.0, to: 10.0, count: 64, exactness };
            assert!(sample_series(&m, Arm::Blaze, empty, &f, &f).is_empty());
            assert!(sample_series(&m, Arm::Blaze, reversed, &f, &f).is_empty());
        }
    }

    #[test]
    fn the_as_run_line_is_visibly_jagged_where_the_model_line_is_perfectly_straight() {
        // The complaint this answers, in the owner's terms: a straight line assumes
        // the slope at every x is the same, and during real training it is not. So
        // the test is about slopes, not about the values themselves. Over a stretch
        // where the exact model is a single straight segment - after settling, with
        // no knot in sight - the exact line must have one slope and the drawn line
        // must have many.
        let m = model("attention");
        let f = |v: f64| v as f32;
        let (from, to) = (600.0, 1400.0); // wholly past the settle knot at 446
        let slopes = |exactness| -> Vec<f32> {
            sample_series(
                &m,
                Arm::Blaze,
                SeriesRequest { from, to, count: 400, exactness },
                &f,
                &f,
            )
            .windows(2)
                .map(|w| (w[1].y - w[0].y) / (w[1].x - w[0].x))
                .collect()
        };

        // Measured relative to the slope itself. An absolute epsilon here has to be
        // below f32 resolution to mean "straight", and it is not: the exact line's
        // slopes are seconds-per-step around 0.042 computed on f32 y values near 80,
        // so they disagree in the seventh decimal place purely from rounding. The
        // ratio is the property that actually distinguishes a ruler from a walk.
        let spread = |s: &[f32]| {
            let lo = s.iter().cloned().fold(f32::INFINITY, f32::min);
            let hi = s.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mean: f32 = s.iter().sum::<f32>() / s.len() as f32;
            (hi - lo) / mean
        };

        let exact = slopes(Exactness::Model);
        assert!(
            spread(&exact) < 1e-4,
            "the exact line was not straight over a segment with no knot: its slope varied by {:.6}%",
            spread(&exact) * 100.0
        );

        let drawn = slopes(Exactness::AsRun);
        assert!(
            spread(&drawn) > 0.005,
            "the as-run line is as flat as the model: its slope varied by only {:.4}%",
            spread(&drawn) * 100.0
        );
        assert!(
            spread(&drawn) > spread(&exact) * 50.0,
            "drawn slope spread {:.6} is not meaningfully above the exact line's {:.6}",
            spread(&drawn),
            spread(&exact)
        );
        // And it must wobble repeatedly rather than bending once. A line that curved
        // smoothly away and back would pass both spread checks above while looking
        // nothing like a training curve, so what is counted is how often the slope
        // crosses its own average.
        let mean: f32 = drawn.iter().sum::<f32>() / drawn.len() as f32;
        let crossings = drawn
            .windows(2)
            .filter(|w| (w[0] - mean).signum() != (w[1] - mean).signum())
            .count();
        assert!(
            crossings >= 5,
            "the as-run line crossed its own average slope only {crossings} times in 800 steps, so it bends rather than wobbles"
        );
    }

    #[test]
    fn the_two_curves_stay_on_top_of_each_other_at_the_scale_the_chart_draws() {
        // Jagged must mean textured, not relocated. If the drawn line drifted a
        // visible distance from the model, the chart would disagree with the clock
        // beside it and the crossover marker would sit off its own line.
        let m = model("attention");
        let f = |v: f64| v as f32;
        let at = |exactness| SeriesRequest { from: 0.0, to: 2000.0, count: 400, exactness };
        let exact = sample_series(&m, Arm::Blaze, at(Exactness::Model), &f, &f);
        let drawn = sample_series(&m, Arm::Blaze, at(Exactness::AsRun), &f, &f);
        for (a, b) in exact.iter().zip(&drawn) {
            // Both axes are the identity here, so y is seconds. Attention's whole run
            // to step 2000 is about 85 s, and a tenth of a second is well under a
            // pixel at any height this chart is ever given.
            assert!(
                (a.y - b.y).abs() < 0.1,
                "the drawn line left the model by {:.3}s at step {}",
                (a.y - b.y).abs(),
                a.x
            );
        }
    }
}
