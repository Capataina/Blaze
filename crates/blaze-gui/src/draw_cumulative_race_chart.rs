//! The main chart: cumulative training time for all three arms, with the model
//! extended forward as a dashed forecast and the crossover marked before the solid
//! lines reach it.
//!
//! Drawing the prediction first and letting the live lines arrive at it is the whole
//! point of the animation, and it is the project's own method rendered: derive the
//! crossing from the arithmetic, then watch it happen. So the x-domain always keeps
//! the crossover on screen, even at step 10.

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
    let y_step = nice_tick_step(y_max, 4.0);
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
        let points = sample_series(model, arm, step, horizon, &to_x, &to_y);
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
    for arm in Arm::ALL {
        let points = sample_series(model, arm, 0.0, step.min(horizon), &to_x, &to_y);
        if points.len() < 2 {
            continue;
        }
        let width = if arm == Arm::Blaze { 2.4 } else { 1.5 };
        painter.add(egui::Shape::line(points, Stroke::new(width, arm_colour(arm))));
    }

    // The live head, so the eye can find "now" without hunting.
    if step > 0.0 && step <= horizon {
        for arm in Arm::ALL {
            let p = Pos2::new(to_x(step), to_y(model.cumulative_seconds(arm, step)));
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

/// Samples one arm between two steps. The series is piecewise linear with at most two
/// knots, so a modest sample count is exact everywhere except at the knots, and both
/// knots are added explicitly so a corner is never rounded off by the sampling grid.
fn sample_series(
    model: &RaceModel,
    arm: Arm,
    from: f64,
    to: f64,
    to_x: &impl Fn(f64) -> f32,
    to_y: &impl Fn(f64) -> f32,
) -> Vec<Pos2> {
    if to <= from {
        return Vec::new();
    }
    let mut steps: Vec<f64> = Vec::with_capacity(70);
    let count = 64;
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
        .map(|s| Pos2::new(to_x(s), to_y(model.cumulative_seconds(arm, s))))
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
        let points = sample_series(&m, Arm::Blaze, 0.0, 1000.0, &identity_x, &identity_y);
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
        assert!(sample_series(&m, Arm::Blaze, 0.0, 0.0, &f, &f).is_empty());
        assert!(sample_series(&m, Arm::Blaze, 100.0, 10.0, &f, &f).is_empty());
    }
}
