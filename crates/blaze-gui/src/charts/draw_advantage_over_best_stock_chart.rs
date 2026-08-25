//! The second chart: one line, showing what Blaze is actually worth against the best
//! stock setting.
//!
//! **This replaces a "gap behind the leader" design that was rejected**, and the
//! reason is worth keeping. That chart drew all three arms as distance behind
//! whichever was currently ahead, so every line was non-negative, the leader sat
//! pinned at zero, and a change of leader made two lines swap places for reasons the
//! chart itself could not show. It measured the wrong thing and confused people.
//!
//! This one plots a single quantity: `best_stock_time - blaze_time`, in seconds.
//! Below the line, Blaze is behind and is still repaying the selection fee. Above it,
//! Blaze is ahead. The zero crossing is the fee being repaid, and it is the same
//! event the main chart marks with a diamond, which is the point: one number, two
//! views, and the viewer can tie them together.

use crate::theme::design_tokens::{BLAZE, DIM, FLAME_1, GROUND, HAIRLINE_BRIGHT, MUTED, STOCK_A, mono};
use crate::charts::draw_chart_primitives::{dashed_polyline, draw_hover_readout, map_range, nice_tick_step};
use crate::components::draw_letter_spaced_label::{draw_letter_spaced_text, em_spacing};
use crate::model::simulate_race_from_measured_rates::RaceModel;
use egui::{Align2, Painter, Pos2, Rect, Stroke, Vec2};

pub fn draw(
    painter: &Painter,
    area: Rect,
    model: &RaceModel,
    step: f64,
    horizon: f64,
    hover: Option<Pos2>,
) {
    let plot = Rect::from_min_max(
        Pos2::new(area.left() + 46.0, area.top() + 14.0),
        Pos2::new(area.right() - 12.0, area.bottom() - 4.0),
    );
    if plot.width() < 40.0 || plot.height() < 24.0 {
        return;
    }

    // `.ch-head h3{letter-spacing:.08em}`.
    draw_letter_spaced_text(
        painter,
        Pos2::new(area.left() + 46.0, area.top()),
        Align2::LEFT_TOP,
        "BLAZE VS THE BEST STOCK SETTING",
        mono(9.5),
        MUTED,
        em_spacing(9.5, 0.08),
    );
    // The honesty contract for every jagged line in the app, painted on the chart
    // that carries the most of it. This chart plots a difference, so it wears two
    // arms' bands at once and is the line most likely to make a viewer wonder what
    // exactly is being claimed. Painted rather than laid out: the lane is a fixed
    // single screen and has no spare row.
    painter.text(
        Pos2::new(area.right() - 12.0, area.top()),
        Align2::RIGHT_TOP,
        "the band is measured, the wobble inside it is not",
        mono(9.0),
        DIM,
    );

    // The domain is symmetric about zero so that "ahead" and "behind" are read at the
    // same scale. A viewer comparing a 0.4 s debt against a 2 s lead on two different
    // scales would draw the wrong conclusion from the picture.
    // Both curves feed the domain. The drawn line carries two arms' wobble, so on a
    // workload where the exact advantage sits near zero for a long stretch it is the
    // wobble that sets the extremes, and a domain fitted to the exact curve alone
    // would let the drawn line run outside its own plot.
    let extreme = (0..=48)
        .map(|i| {
            let s = horizon * i as f64 / 48.0;
            model
                .advantage_seconds(s)
                .abs()
                .max(model.noisy_advantage_seconds(s).abs())
        })
        .fold(0.05f64, f64::max)
        * 1.2;

    let to_x = |s: f64| map_range(s, (0.0, horizon), (plot.left(), plot.right()));
    let to_y = |v: f64| map_range(v, (-extreme, extreme), (plot.bottom(), plot.top()));

    // ── the zero line, which is the whole reference ───────────────────────────
    let zero_y = to_y(0.0);
    painter.line_segment(
        [Pos2::new(plot.left(), zero_y), Pos2::new(plot.right(), zero_y)],
        Stroke::new(1.0, HAIRLINE_BRIGHT),
    );
    painter.text(
        Pos2::new(plot.left() - 6.0, zero_y),
        Align2::RIGHT_CENTER,
        "even",
        mono(9.5),
        MUTED,
    );

    let tick = nice_tick_step(extreme, 2.0);
    for sign in [-1.0, 1.0] {
        let v = tick * sign;
        if v.abs() <= extreme {
            painter.text(
                Pos2::new(plot.left() - 6.0, to_y(v)),
                Align2::RIGHT_CENTER,
                format!("{v:+.1}"),
                mono(9.0),
                DIM,
            );
        }
    }
    // The corner captions are painted AFTER the lines, at the end of this function:
    // painted here they sat underneath the dashed projection, which struck
    // "ahead, seconds saved" through at any horizon where the forecast climbs into
    // the top-right corner (owner screenshot, 2026-08-24).

    // The live half plots the difference of the two *drawn* walks, so it inherits
    // both arms' wobble and is the noisiest line in the app: two independent bands
    // subtracted. That is honest rather than unfortunate. A viewer watching a lead
    // of a few tenths of a second emerge should see it emerge out of noise, because
    // that is what distinguishes a real 1.9 ms/step advantage from a rounding
    // artefact. The forecast half stays on the exact model, as everywhere else.
    let sample = |from: f64, to: f64, count: usize, as_run: bool| -> Vec<Pos2> {
        if to <= from {
            return Vec::new();
        }
        (0..=count)
            .map(|i| {
                let s = from + (to - from) * i as f64 / count as f64;
                let v = if as_run {
                    model.noisy_advantage_seconds(s)
                } else {
                    model.advantage_seconds(s)
                };
                Pos2::new(to_x(s), to_y(v))
            })
            .collect()
    };

    // Lines clip to the plot. The y-domain samples the noisy curve at 49 points,
    // and the crate's own record flags that an excursion past it "becomes
    // reachable the moment another architecture" reaches this lane — which the
    // workload picker has now done. Same defence as the gap chart: an excursion
    // degrades to a trimmed line, never to paint across the pane.
    let line_painter = painter.with_clip_rect(plot.expand2(Vec2::new(1.0, 2.0)));
    // Forecast first, so the live line draws over it.
    let ahead = sample(step, horizon, 80, false);
    dashed_polyline(&line_painter, &ahead, Stroke::new(1.3, BLAZE.gamma_multiply(0.5)), 5.0, 5.0);

    // One sample per pixel column, for the anti-aliasing reason recorded on the
    // cumulative chart's live lines.
    let resolution = (plot.width().ceil() as usize).clamp(64, 4096);
    let live = sample(0.0, step.min(horizon), resolution, true);
    if live.len() >= 2 {
        line_painter.add(egui::Shape::line(live.clone(), Stroke::new(2.0, BLAZE)));
        if let Some(head) = live.last() {
            line_painter.circle_filled(*head, 3.0, BLAZE);
        }
    }

    // The zero crossing, labelled where it happens rather than in a caption.
    if let Some(n) = model.crossover_step_vs_best_stock()
        && n <= horizon
    {
        let x = to_x(n);
        crate::charts::draw_cumulative_race_chart::draw_diamond(painter, Pos2::new(x, zero_y), 4.0, FLAME_1);
    }

    // Corner captions last, on a GROUND chip, so no line can strike them through.
    for (pos, anchor, text, colour) in [
        (
            Pos2::new(plot.right() - 2.0, plot.top() + 1.0),
            Align2::RIGHT_TOP,
            "ahead, seconds saved",
            BLAZE.gamma_multiply(0.8),
        ),
        (
            Pos2::new(plot.right() - 2.0, plot.bottom() - 1.0),
            Align2::RIGHT_BOTTOM,
            "behind, fee not yet repaid",
            STOCK_A.gamma_multiply(0.8),
        ),
    ] {
        let galley = painter.layout_no_wrap(text.to_string(), mono(9.0), colour);
        let rect = anchor.anchor_size(pos, galley.size());
        painter.rect_filled(rect.expand2(Vec2::new(4.0, 1.0)), 2.0, GROUND);
        painter.galley(rect.min, galley, colour);
    }

    // What Blaze is worth at the hovered step, exact, and said in words as well as a
    // number: the sign is the whole point of this chart and a bare "-0.42 s" is easy to
    // read the wrong way round.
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
        let advantage = model.advantage_seconds(hovered_step);
        let (colour, wording) = if advantage >= 0.0 {
            (BLAZE, "ahead")
        } else {
            (STOCK_A, "still repaying")
        };
        draw_hover_readout(
            painter,
            plot,
            pointer.x,
            &format!("step {}", hovered_step.max(0.0).round() as u64),
            &[(colour, format!("{:+.2} s  {wording}", advantage))],
        );
    }
}

#[cfg(test)]
mod tests {
    use crate::model::load_measured_rates::MeasuredRates;
    use crate::model::simulate_race_from_measured_rates::RaceModel;

    fn model(key: &str) -> RaceModel {
        let r = MeasuredRates::load_embedded();
        RaceModel::new(r.architecture(key).unwrap().clone())
    }

    #[test]
    fn the_plotted_quantity_starts_at_zero_dips_negative_then_turns_positive() {
        // The shape of this line is the argument the chart makes, so it is asserted
        // rather than left to the eye.
        let m = model("attention");
        assert_eq!(m.advantage_seconds(0.0), 0.0);
        let during_sampling = m.advantage_seconds(300.0);
        assert!(during_sampling < 0.0, "blaze was not behind while sampling: {during_sampling}");
        let n = m.crossover_step_vs_best_stock().unwrap();
        assert!(m.advantage_seconds(n - 20.0) < 0.0, "already ahead before the crossover");
        assert!(m.advantage_seconds(n + 20.0) > 0.0, "still behind after the crossover");
        assert!((m.advantage_seconds(n)).abs() < 1e-6, "the line does not touch zero at the crossover");
    }

    #[test]
    fn on_an_architecture_with_no_crossover_the_line_never_rises_above_zero() {
        // The honest case. mlp1025, chain and cnn all end with Blaze matching the best
        // stock rate, so the line flattens at minus the fee and stays there. A chart
        // that curved upward here would be inventing a win.
        for key in ["mlp1025", "chain", "cnn"] {
            let m = model(key);
            for step in [0.0, 50.0, 500.0, 20_000.0, 5_000_000.0] {
                assert!(
                    m.advantage_seconds(step) <= 1e-9,
                    "{key} claimed to be ahead by {} at step {step}",
                    m.advantage_seconds(step)
                );
            }
            // And it flattens rather than sinking forever.
            let a = m.advantage_seconds(100_000.0);
            let b = m.advantage_seconds(200_000.0);
            assert!((a - b).abs() < 1e-6, "{key}: the gap kept growing after settling");
        }
    }

    #[test]
    fn the_drawn_line_wanders_around_the_exact_one_without_ever_leaving_it() {
        // This chart plots a difference, so it carries two arms' bands and is the
        // most volatile line in the app. Both halves of that need holding: it has to
        // actually move, and it has to stay a decoration of the exact curve rather
        // than a second, differently-shaped claim.
        let m = model("attention");
        let mut departures = 0;
        for i in 0..=2000 {
            let s = f64::from(i);
            let exact = m.advantage_seconds(s);
            let drawn = m.noisy_advantage_seconds(s);
            if (drawn - exact).abs() > 1e-9 {
                departures += 1;
            }
            assert!(
                (drawn - exact).abs() < 0.15,
                "at step {s} the drawn advantage was {drawn:.4}s against an exact {exact:.4}s"
            );
        }
        assert!(departures > 1900, "the drawn line barely left the exact one");
    }

    #[test]
    fn the_line_is_finite_across_a_very_long_run() {
        for key in ["attention", "mlp1025", "chain", "cnn"] {
            let m = model(key);
            for i in 0..200 {
                let v = m.advantage_seconds(i as f64 * 100_000.0);
                assert!(v.is_finite(), "{key} produced {v}");
            }
        }
    }
}
