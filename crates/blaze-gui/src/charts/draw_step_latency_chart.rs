//! The third chart: what one step costs, for each arm, as the run goes on.
//!
//! **Why this exists, when the cumulative chart already carries the wobble.** It does
//! carry it, and at the scale that chart is drawn at nobody can see it, which is not a
//! bug in either chart. Cumulative time is a running total, and a running total of
//! four hundred steps that each vary by half a percent deviates from its own straight
//! line by about a millisecond and a half. On a 17-second axis that is three
//! hundredths of a point: correct, invisible, and it would stay invisible however
//! honestly it was computed. Exaggerating it to make it show would be inventing
//! variability the machine never had.
//!
//! Per-step latency is where the variation actually lives, at full amplitude, which
//! is what "during real training latency isn't the same, it jumps around" describes.
//! So the wobble is drawn where it is true *and* visible, rather than only where it
//! is true.
//!
//! It earns its place twice over, because it is also the only view in the app that
//! shows the planner's decision as a thing that happens to the machine: the adaptive
//! arm's band sits level through the warm-up, lifts while candidates are rotated, and
//! drops to the settled rate at the commit. On the cumulative chart that is a faint
//! change of slope. Here it is a step.

use crate::theme::design_tokens::{DIM, MUTED, mono};
use crate::charts::draw_chart_primitives::{draw_hover_readout, map_range};
use crate::charts::draw_cumulative_race_chart::arm_colour;
use crate::components::draw_letter_spaced_label::{draw_letter_spaced_text, em_spacing};
use crate::model::simulate_race_from_measured_rates::{Arm, RaceModel};
use egui::{Align2, Painter, Pos2, Rect, Stroke};

pub fn draw(
    painter: &Painter,
    area: Rect,
    model: &RaceModel,
    step: f64,
    horizon: f64,
    hover: Option<Pos2>,
) {
    let plot = Rect::from_min_max(
        Pos2::new(area.left() + 46.0, area.top() + 13.0),
        Pos2::new(area.right() - 12.0, area.bottom() - 2.0),
    );
    if plot.width() < 40.0 || plot.height() < 18.0 {
        return;
    }

    // `.ch-head h3{letter-spacing:.08em}`, applied to every chart header for the
    // same reason it applies to the first: consistency across three views that read
    // as one card.
    draw_letter_spaced_text(
        painter,
        Pos2::new(area.left() + 46.0, area.top()),
        Align2::LEFT_TOP,
        "MILLISECONDS PER STEP",
        mono(9.5),
        MUTED,
        em_spacing(9.5, 0.08),
    );

    // The domain covers every rate any arm ever runs at, including the sampling
    // phase, so the adaptive arm's excursion while it rotates candidates stays on
    // screen instead of being clipped at the top. Bands are added at the edges so a
    // line at an extreme rate is not drawn on the frame itself.
    let arch = model.architecture();
    let rates = [
        arch.stock_full_ms,
        arch.stock_none_ms,
        arch.blaze.sampling_avg_ms,
        arch.blaze.settled_ms,
    ];
    let widest_band = Arm::ALL
        .iter()
        .map(|a| model.noise_band_pct(*a))
        .fold(0.0f64, f64::max)
        / 100.0;
    let low = rates.iter().cloned().fold(f64::INFINITY, f64::min) * (1.0 - widest_band) * 0.98;
    let high = rates.iter().cloned().fold(0.0f64, f64::max) * (1.0 + widest_band) * 1.02;

    let to_x = |s: f64| map_range(s, (0.0, horizon), (plot.left(), plot.right()));
    let to_y = |ms: f64| map_range(ms, (low, high), (plot.bottom(), plot.top()));

    // Two labelled rates rather than a tick ladder: this strip is short, and the
    // numbers that matter are the fastest and slowest a step ever costs here.
    for (ms, label) in [(low, format!("{low:.0}")), (high, format!("{high:.0}"))] {
        painter.text(
            Pos2::new(plot.left() - 6.0, to_y(ms)),
            Align2::RIGHT_CENTER,
            label,
            mono(9.0),
            DIM,
        );
    }
    painter.line_segment(
        [plot.left_top(), plot.left_bottom()],
        Stroke::new(1.0, crate::theme::design_tokens::HAIRLINE),
    );

    // One sample per pixel column. At a long horizon several steps share a column and
    // the fast octave of the noise fills it, which is exactly how a real per-step
    // latency plot reads when it is zoomed out: a band with texture rather than a
    // line. Nothing is being hidden by that, since the band's height is the measured
    // spread either way.
    let resolution = (plot.width().ceil() as usize).clamp(64, 4096);
    let visible = step.min(horizon);
    if visible <= 0.0 {
        return;
    }
    for arm in Arm::ALL {
        let points: Vec<Pos2> = (0..=resolution)
            .map(|i| {
                let s = visible * i as f64 / resolution as f64;
                Pos2::new(to_x(s), to_y(model.noisy_step_ms(arm, s)))
            })
            .collect();
        if points.len() < 2 {
            continue;
        }
        let width = if arm == Arm::Blaze { 1.5 } else { 1.0 };
        painter.add(egui::Shape::line(
            points,
            Stroke::new(width, arm_colour(arm).gamma_multiply(0.85)),
        ));
    }

    // The exact rate each arm is running at the hovered step, which on the adaptive arm
    // is the sampling average before the commit and the settled rate after it. The
    // drawn band wobbles inside its measured spread; the readout does not.
    if let Some(pointer) = hover.filter(|p| plot.contains(*p)) {
        // Rounded once and used for both the header and the values, so the step named
        // and the figure printed describe the same step.
        let hovered_step = map_range(
            pointer.x as f64,
            (plot.left() as f64, plot.right() as f64),
            (0.0, horizon as f32),
        )
        .max(0.0)
        .round() as f64;
        let rows: Vec<(egui::Color32, String)> = Arm::ALL
            .iter()
            .map(|arm| {
                (
                    arm_colour(*arm),
                    format!("{:>6.1} ms  {}", model.step_ms(*arm, hovered_step), arm.key()),
                )
            })
            .collect();
        draw_hover_readout(
            painter,
            plot,
            pointer.x,
            &format!("step {}", hovered_step.max(0.0).round() as u64),
            &rows,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::load_measured_rates::MeasuredRates;

    fn model(key: &str) -> RaceModel {
        let r = MeasuredRates::load_embedded();
        RaceModel::new(r.architecture(key).unwrap().clone())
    }

    #[test]
    fn every_rate_an_arm_ever_runs_at_fits_inside_the_drawn_domain() {
        // The failure this prevents is silent: a sampling phase drawn above the top
        // of the plot looks like a flat line pinned to the frame, which reads as the
        // planner doing nothing during precisely the phase where it does everything.
        for key in ["attention", "mlp1025", "chain", "cnn"] {
            let m = model(key);
            let a = m.architecture();
            let widest = Arm::ALL
                .iter()
                .map(|x| m.noise_band_pct(*x))
                .fold(0.0f64, f64::max)
                / 100.0;
            let rates = [
                a.stock_full_ms,
                a.stock_none_ms,
                a.blaze.sampling_avg_ms,
                a.blaze.settled_ms,
            ];
            let low = rates.iter().cloned().fold(f64::INFINITY, f64::min) * (1.0 - widest) * 0.98;
            let high = rates.iter().cloned().fold(0.0f64, f64::max) * (1.0 + widest) * 1.02;
            for arm in Arm::ALL {
                for s in (0..2000).step_by(3) {
                    let ms = m.noisy_step_ms(arm, f64::from(s));
                    assert!(
                        ms >= low && ms <= high,
                        "{key}/{} at step {s} costs {ms:.3}ms, outside the drawn {low:.3}..{high:.3}",
                        arm.key()
                    );
                }
            }
        }
    }

    #[test]
    fn the_adaptive_arms_latency_visibly_steps_down_when_the_planner_commits() {
        // The thing this chart exists to make visible, asserted rather than left to
        // the eye: sampling costs more than settling, and the drop happens at the
        // settle step rather than somewhere near it.
        let m = model("attention");
        let settle = m.architecture().blaze.settle_step as f64;
        let while_sampling = m.noisy_step_ms(Arm::Blaze, settle - 30.0);
        let after_settling = m.noisy_step_ms(Arm::Blaze, settle + 30.0);
        assert!(
            after_settling < while_sampling,
            "settling did not lower the per-step cost: {while_sampling:.3} then {after_settling:.3}"
        );
        // And the drop has to be bigger than the wobble, or it is not a step, it is
        // noise that happens to point downward.
        let band = m.noise_band_pct(Arm::Blaze) / 100.0;
        let drop = (while_sampling - after_settling) / while_sampling;
        assert!(
            drop > band * 2.0,
            "the settle drop of {:.3}% is not clear of a {:.3}% band",
            drop * 100.0,
            band * 100.0
        );
    }

    #[test]
    fn the_stock_arms_stay_level_because_nothing_about_them_ever_changes() {
        // The control. Neither stock arm ever changes plan, so its latency must
        // wander inside its band and never trend.
        let m = model("attention");
        for arm in [Arm::StockFull, Arm::StockNone] {
            let exact = m.rate_ms(arm);
            let band = m.noise_band_pct(arm) / 100.0;
            for s in (0..5000).step_by(11) {
                let ms = m.noisy_step_ms(arm, f64::from(s));
                assert!(
                    ((ms - exact) / exact).abs() <= band + 1e-12,
                    "{} left its band at step {s}: {ms:.4} against {exact:.4}",
                    arm.key()
                );
            }
        }
    }
}
