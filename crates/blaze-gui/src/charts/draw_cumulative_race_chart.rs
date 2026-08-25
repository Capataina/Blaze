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
//!
//! **There are three layers here, not two, and the third is openly presentational.**
//! The exact model is the arithmetic. The honest wobble is the arm's own measured band
//! applied as a walk, and it is real but invisible at this scale: about a thirtieth of
//! a point over four hundred steps, which this crate's findings once recorded as a
//! reason to leave the cumulative lines straight. That decline was overruled - a rising
//! line that reads like a ruler does not read like training - so a third layer,
//! [`as_run_polylines`], displaces the drawn line by a visible amount derived from the
//! same per-arm measured bands.
//!
//! That third layer is decoration, and it is fenced so it cannot become a claim. It is
//! bounded by a fraction of the distance to the nearest other line, so no two lines can
//! swap order and no crossing can move. It fades to nothing at the live head, so the
//! endpoint agrees with the clock beside it. It never touches the dashed forecast,
//! which stays the clean arithmetic - prediction smooth over reality jagged, which is
//! the picture this chart exists to draw. And it lives here rather than in the model,
//! so `RaceModel::noisy_cumulative_seconds` and every headless figure drawn from it are
//! byte-for-byte what they were.

use crate::theme::design_tokens::{BLAZE, DIM, FLAME_1, MUTED, STOCK_A, STOCK_B, TEXT, mono};
use crate::charts::draw_chart_primitives::{
    dashed_polyline, draw_axis_frame, draw_hover_readout, draw_x_tick, draw_y_tick, map_range,
    nice_tick_step,
};
use crate::model::sample_step_time_noise::per_step_noise;
use crate::model::simulate_race_from_measured_rates::{Arm, RaceModel};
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

/// The plot's horizontal insets, public so a caller mapping pointer x back to a
/// step (the lane's click-to-seek) uses the same numbers the chart drew with.
pub const PLOT_INSET_LEFT: f32 = 46.0;
pub const PLOT_INSET_RIGHT: f32 = 12.0;

pub fn draw(
    painter: &Painter,
    area: Rect,
    model: &RaceModel,
    step: f64,
    hover: Option<Pos2>,
) {
    // Room on the left for second labels and below for step labels.
    let plot = Rect::from_min_max(
        Pos2::new(area.left() + PLOT_INSET_LEFT, area.top() + 8.0),
        Pos2::new(area.right() - PLOT_INSET_RIGHT, area.bottom() - 20.0),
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
            SeriesRequest { from: step, to: horizon, count: 64 },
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
    let lines = as_run_polylines(model, step.min(horizon), resolution, &to_x, &to_y);
    for arm in Arm::ALL {
        let points = &lines[arm_index(arm)];
        if points.len() < 2 {
            continue;
        }
        let width = if arm == Arm::Blaze { 2.4 } else { 1.5 };
        painter.add(egui::Shape::line(points.clone(), Stroke::new(width, arm_colour(arm))));
    }

    // The live head, so the eye can find "now" without hunting. It sits on the drawn
    // line rather than on the exact one, or it would float off its own curve.
    if step > 0.0 && step <= horizon {
        for arm in Arm::ALL {
            let p = Pos2::new(to_x(step), to_y(model.noisy_cumulative_seconds(arm, step)));
            painter.circle_filled(p, if arm == Arm::Blaze { 3.0 } else { 2.0 }, arm_colour(arm));
        }
    }

    // Hovering reads the exact model at the hovered step, never the drawn line: the
    // decoration exists to make the shape honest, and a number a viewer could quote is
    // the one place it must not reach.
    if let Some(pointer) = hover.filter(|p| plot.contains(*p)) {
        // Rounded once, here, and used for both the header and the values. A step is a
        // whole number of training steps, and reading the rows at the fractional step
        // under the cursor while the header names the rounded one prints a figure that
        // belongs to neither.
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
                    format!("{:>7.2} s  {}", model.cumulative_seconds(*arm, hovered_step), arm.key()),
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

    // The y axis used to carry a "seconds of training spent" caption here. It was
    // drawn hard against the plot's top-left corner, where it crowds the topmost
    // gridline and its own first tick label, and it said nothing the chart was not
    // already saying twice: the card header reads CUMULATIVE TRAINING TIME and every y
    // tick is written with its unit ("0 s", "20 s", "40 s"). Removed rather than
    // relocated, because the honest fix for a redundant label is not a better position.
    painter.text(
        plot.right_bottom() + Vec2::new(0.0, 16.0),
        Align2::RIGHT_TOP,
        "training steps",
        mono(9.5),
        DIM,
    );
    let _ = TEXT;
}

pub fn arm_index(arm: Arm) -> usize {
    match arm {
        Arm::StockFull => 0,
        Arm::StockNone => 1,
        Arm::Blaze => 2,
    }
}

/// The widest the whole band of lines is ever displaced, in points.
///
/// **This is presentation, and it is the one number in the chart that is not
/// measured.** The honest cumulative wobble is real and invisible: a running total of
/// four hundred steps each varying by attention's measured 0.46% leaves its own
/// straight line by about 1.6 ms, which on a 17-second axis is a thirtieth of a point.
/// The crate's own findings recorded that as a reason *not* to draw a jagged cumulative
/// line at all, and the owner has since overruled it - the rising lines must read like
/// training rather than like a ruler. So the amplitude below is chosen to be visible,
/// and everything around it exists to make sure that visibility cannot lie.
///
/// This is the **common** component: the same displacement applied to all three arms at
/// a given step. That is what lets it be large enough to see. An identical shift
/// cancels out of every pairwise difference, so no two lines can change order and no
/// crossing can move, at any amplitude whatsoever - the guarantee is algebraic rather
/// than a bound that has to be checked. It also has the more honest physical reading of
/// the two: the three arms are one machine running three ways, and a thermal tide is
/// shared by everything on it. The per-step noise module already models exactly that as
/// its slowest octave.
const COMMON_JITTER_POINTS: f32 = 3.4;

/// The widest one arm is displaced *relative to its neighbours*, in points.
///
/// Kept far smaller than the common component and additionally bounded by the gap
/// below, because this is the part that can genuinely reorder two lines. Its job is
/// only to stop three lines reading as one rigid ribbon where they are far enough apart
/// to have room for individual texture.
const DIFFERENTIAL_JITTER_POINTS: f32 = 1.6;

/// The fraction of the distance to the nearest other arm that the differential
/// component may use.
///
/// **This is what makes the differential part safe.** Two lines can only swap order if
/// they move toward each other by more than the gap between them; with each capped at
/// 0.4 of that gap, the worst case closes 0.8 of it and the ordering cannot change.
///
/// It also tapers where it matters most. As two arms converge on a crossing the gap
/// goes to zero and so does the differential jitter, so the lines arrive at the diamond
/// cleanly separated only by what the arithmetic says. At step zero every arm sits at
/// exactly zero seconds, the gap is zero, and all three lines start pinned together
/// with no special case for it.
///
/// The reason this cannot carry the whole effect, and why the common component exists:
/// on the lane's own workload the three arms sit within a fifth of a second of each
/// other for most of the run, which on a 40-second axis is well under a point. Gap
/// bounding alone therefore suppressed the jitter to roughly a quarter of a point
/// exactly where the viewer is looking, which is how this was measured rather than
/// assumed - the first version of this chart drew a provably safe and entirely
/// invisible wobble.
const GAP_FRACTION: f32 = 0.4;

/// How many points before the live head the jitter fades out over.
///
/// The head is the number a viewer reads off the clock beside the chart, so the drawn
/// line has to arrive at the model exactly rather than a couple of points above it.
/// Fading over a short distance keeps the endpoint honest without a visible flat spot.
const HEAD_TAPER_POINTS: f32 = 9.0;

/// The lane the shared, common-mode component is drawn from. Distinct from all three
/// per-arm lanes so the tide is its own signal rather than one arm's luck imposed on
/// the others.
const COMMON_JITTER_LANE: f64 = 8100.0;

/// The presentational noise's own lane offsets, one per arm.
///
/// Deliberately distinct from the lanes the model uses for the honest wobble, which are
/// private to it. This is a second, decorative use of the same generator and it says so
/// rather than reaching for a constant it does not own. What *is* shared, and is the
/// part that matters, is the per-arm measured band: an arm whose bench samples spread
/// more is drawn jaggier, in the same proportion.
const JITTER_LANES: [f64; 3] = [3100.0, 4100.0, 5100.0];

/// The three drawn lines, jitter included, sampled on one shared grid.
///
/// They are built together rather than one arm at a time because each line's jitter is
/// bounded by its distance to the *other* lines, which cannot be known from inside a
/// single-arm loop. The distances are measured on the exact model rather than on the
/// drawn positions: sizing a displacement from an already-displaced value would be
/// circular, and the honest wobble is a thirtieth of a point anyway.
fn as_run_polylines(
    model: &RaceModel,
    upto: f64,
    resolution: usize,
    to_x: &impl Fn(f64) -> f32,
    to_y: &impl Fn(f64) -> f32,
) -> [Vec<Pos2>; 3] {
    let v = as_run_polylines_for(model, &Arm::ALL, upto, resolution, to_x, to_y);
    let mut it = v.into_iter();
    [it.next().unwrap(), it.next().unwrap(), it.next().unwrap()]
}

/// The generalised as-run sampler: the same three-layer construction (honest wobble,
/// shared tide, gap-bounded differential) over ANY arm subset, so every cumulative
/// chart in the app - the headline's three arms, the guessed lanes' two - draws the
/// same visibly jagged lines. Jaggedness is universal by rule, not a headline-lane
/// feature; this function is what makes the rule one implementation.
pub fn as_run_polylines_for(
    model: &RaceModel,
    arms: &[Arm],
    upto: f64,
    resolution: usize,
    to_x: &impl Fn(f64) -> f32,
    to_y: &impl Fn(f64) -> f32,
) -> Vec<Vec<Pos2>> {
    let mut lines: Vec<Vec<Pos2>> = arms.iter().map(|_| Vec::new()).collect();
    if upto <= 0.0 {
        return lines;
    }

    let mut steps: Vec<f64> = (0..=resolution)
        .map(|i| upto * i as f64 / resolution as f64)
        .collect();
    let b = &model.architecture().blaze;
    for knot in [b.warm_end_step as f64, b.settle_step as f64] {
        if knot > 0.0 && knot < upto {
            steps.push(knot);
        }
    }
    steps.sort_by(|a, b| a.partial_cmp(b).unwrap());

    // Scaled so the arm with the widest measured band is the one drawn at full
    // amplitude, and every other arm in proportion to its own spread.
    let widest_band = arms
        .iter()
        .map(|a| model.noise_band_pct(*a))
        .fold(0.0f64, f64::max);
    // The shared tide is scaled by the arms' mean band, so a workload the bench found
    // quiet is drawn quieter than one it found noisy. An architecture whose bands are
    // all zero gets no decoration at all, which is the same escape hatch the honest
    // wobble has.
    let mean_band =
        arms.iter().map(|a| model.noise_band_pct(*a)).sum::<f64>() / arms.len().max(1) as f64;
    let common_scale = if widest_band > 0.0 { (mean_band / widest_band) as f32 } else { 0.0 };

    let head_x = to_x(upto);

    for s in steps {
        let exact: Vec<f32> = arms
            .iter()
            .map(|a| to_y(model.cumulative_seconds(*a, s)))
            .collect();
        let x = to_x(s);
        let taper = if HEAD_TAPER_POINTS > 0.0 {
            ((head_x - x) / HEAD_TAPER_POINTS).clamp(0.0, 1.0)
        } else {
            1.0
        };

        // One displacement, shared by every arm at this step, so it cancels out of
        // every difference between them.
        let common =
            COMMON_JITTER_POINTS * common_scale * per_step_noise(COMMON_JITTER_LANE, s) as f32;

        for (i, arm) in arms.iter().enumerate() {
            let gap = (0..arms.len())
                .filter(|o| *o != i)
                .map(|o| (exact[i] - exact[o]).abs())
                .fold(f32::INFINITY, f32::min);
            // A single-arm request has no neighbour to be bounded by, so its
            // differential is bounded by the base amplitude alone.
            let gap_bound = if gap.is_finite() { GAP_FRACTION * gap } else { DIFFERENTIAL_JITTER_POINTS };
            let band_ratio = if widest_band > 0.0 {
                (model.noise_band_pct(*arm) / widest_band) as f32
            } else {
                0.0
            };
            let differential = (DIFFERENTIAL_JITTER_POINTS * band_ratio)
                .min(gap_bound)
                * per_step_noise(JITTER_LANES[arm_index(*arm)], s) as f32;
            let honest = to_y(model.noisy_cumulative_seconds(*arm, s));
            lines[i].push(Pos2::new(x, honest + (common + differential) * taper));
        }
    }
    lines
}

/// What to sample, as one value rather than three loose parameters. Bundled because
/// the three travel together and always have, with nothing in the types to stop two
/// bare numbers being swapped at a call site.
struct SeriesRequest {
    from: f64,
    to: f64,
    /// How many points to evaluate. The exact curve is piecewise linear and needs
    /// almost none.
    count: usize,
}

/// Samples one arm's **exact** curve between two steps, for the dashed forecast.
///
/// It carried an `Exactness` switch until the drawn lines moved to
/// [`as_run_polylines`], which has to build all three arms together to size each one's
/// jitter against its neighbours. That left the as-run branch here unreachable, so both
/// it and the switch are gone rather than kept as a variant nothing constructs.
///
/// The series is piecewise linear with at most two knots, so a modest sample count is
/// exact everywhere except at the knots, and both knots are added explicitly so a
/// corner is never rounded off by the sampling grid.
fn sample_series(
    model: &RaceModel,
    arm: Arm,
    request: SeriesRequest,
    to_x: &impl Fn(f64) -> f32,
    to_y: &impl Fn(f64) -> f32,
) -> Vec<Pos2> {
    let SeriesRequest { from, to, count } = request;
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
    use crate::model::load_measured_rates::MeasuredRates;

    fn model(key: &str) -> RaceModel {
        let r = MeasuredRates::load_embedded();
        RaceModel::new(r.architecture(key).unwrap().clone())
    }

    /// A plot mapping roughly matching the real chart, so the point-space bounds below
    /// mean what they mean on screen.
    fn plot_mapping(m: &RaceModel, horizon: f64) -> (impl Fn(f64) -> f32, impl Fn(f64) -> f32) {
        let y_max = Arm::ALL
            .iter()
            .map(|a| m.cumulative_seconds(*a, horizon))
            .fold(0.0f64, f64::max)
            * 1.06;
        let to_x = move |s: f64| map_range(s, (0.0, horizon), (100.0, 1300.0));
        let to_y = move |v: f64| map_range(v, (0.0, y_max), (400.0, 20.0));
        (to_x, to_y)
    }

    /// The invariant the whole gap taper exists for, and it is asserted as the strong
    /// form: not "the crossover marker still sits where it did" but "no two lines ever
    /// swap order anywhere". A crossing that cannot appear or disappear cannot move.
    #[test]
    fn the_presentational_jitter_never_reorders_two_arms_on_any_architecture() {
        for key in ["attention", "mlp1025", "chain", "cnn"] {
            let m = model(key);
            for upto in [40.0, 400.0, 673.0, 1500.0, 20_000.0] {
                let horizon = forecast_horizon(&m, upto);
                let (to_x, to_y) = plot_mapping(&m, horizon);
                let lines = as_run_polylines(&m, upto, 700, &to_x, &to_y);

                for i in 0..3 {
                    for j in (i + 1)..3 {
                        for (n, (a, b)) in lines[i].iter().zip(&lines[j]).enumerate() {
                            // Exact positions decide the true order at this step.
                            let s = upto * n as f64 / lines[i].len().max(1) as f64;
                            let exact_i = to_y(m.cumulative_seconds(Arm::ALL[i], s));
                            let exact_j = to_y(m.cumulative_seconds(Arm::ALL[j], s));
                            // Only assert where the exact curves are meaningfully
                            // apart: where they genuinely touch, either order is
                            // correct and the jitter is zero there anyway.
                            if (exact_i - exact_j).abs() > 1.0 {
                                assert_eq!(
                                    (exact_i - exact_j).signum(),
                                    (a.y - b.y).signum(),
                                    "{key} at step {s:.0}: arms {i} and {j} swapped order \
                                     under the jitter, so a crossing was invented or moved \
                                     (exact {exact_i:.2}/{exact_j:.2}, drawn {:.2}/{:.2})",
                                    a.y,
                                    b.y
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    /// The algebraic half of the crossing guarantee, asserted directly rather than
    /// inferred from the ordering sweep.
    ///
    /// The common component is what makes the wobble large enough to see, so the claim
    /// that it cannot move a crossing has to be checked as the exact statement it is:
    /// the vertical distance between any two drawn lines equals the distance between
    /// the two honest curves, at every sampled step, to within the differential part's
    /// own small bound. Anything the two lines have in common is invisible in their
    /// difference, which is the entire reason a large shared displacement is safe.
    #[test]
    fn the_shared_component_cancels_out_of_every_distance_between_two_arms() {
        for key in ["attention", "mlp1025", "chain", "cnn"] {
            let m = model(key);
            let horizon = forecast_horizon(&m, 1500.0);
            let (to_x, to_y) = plot_mapping(&m, horizon);
            let lines = as_run_polylines(&m, 1500.0, 600, &to_x, &to_y);
            let n = lines[0].len();

            for i in 0..3 {
                for j in (i + 1)..3 {
                    for (k, (a, b)) in lines[i].iter().zip(&lines[j]).enumerate() {
                        let s = 1500.0 * k as f64 / n as f64;
                        let honest_gap = to_y(m.noisy_cumulative_seconds(Arm::ALL[i], s))
                            - to_y(m.noisy_cumulative_seconds(Arm::ALL[j], s));
                        let drawn_gap = a.y - b.y;
                        assert!(
                            (honest_gap - drawn_gap).abs()
                                <= 2.0 * DIFFERENTIAL_JITTER_POINTS + 0.01,
                            "{key}: the distance between arms {i} and {j} moved by {:.3}pt at \
                             step {s:.0}, so the shared component is not cancelling",
                            (honest_gap - drawn_gap).abs()
                        );
                    }
                }
            }
        }
    }

    /// Byte-stable across calls, in any order, at any resolution. The headless pilot's
    /// reproducibility rests on the model rather than on this, but a decoration that
    /// changed shape when asked twice would make every capture unrepeatable and every
    /// screenshot comparison meaningless.
    #[test]
    fn the_jitter_is_a_function_of_the_step_and_answers_identically_every_time() {
        let m = model("attention");
        let horizon = forecast_horizon(&m, 900.0);
        let (to_x, to_y) = plot_mapping(&m, horizon);

        let first = as_run_polylines(&m, 900.0, 512, &to_x, &to_y);
        let second = as_run_polylines(&m, 900.0, 512, &to_x, &to_y);
        for arm in 0..3 {
            assert_eq!(
                first[arm].len(),
                second[arm].len(),
                "arm {arm} produced a different number of points on a second call"
            );
            for (p, q) in first[arm].iter().zip(&second[arm]) {
                assert_eq!(p.to_vec2().to_pos2(), q.to_vec2().to_pos2(), "arm {arm} moved between calls");
            }
        }
    }

    /// The endpoint is the number beside the chart, so the line has to arrive at it.
    #[test]
    fn the_drawn_line_meets_the_model_exactly_at_the_live_head() {
        let m = model("attention");
        for upto in [120.0, 673.0, 2_000.0] {
            let horizon = forecast_horizon(&m, upto);
            let (to_x, to_y) = plot_mapping(&m, horizon);
            let lines = as_run_polylines(&m, upto, 600, &to_x, &to_y);
            for arm in Arm::ALL {
                let last = *lines[arm_index(arm)].last().unwrap();
                let honest = to_y(m.noisy_cumulative_seconds(arm, upto));
                assert!(
                    (last.y - honest).abs() < 0.01,
                    "{} ends {:.3}pt off its own curve at step {upto}, so the line \
                     disagrees with the clock",
                    arm.key(),
                    (last.y - honest).abs()
                );
            }
        }
    }

    /// Visible, or the whole exercise failed. Asserted the same way the honest wobble's
    /// own test is: on the spread of slopes over a stretch where the exact model is a
    /// single straight segment.
    #[test]
    fn the_jitter_makes_the_cumulative_line_visibly_jagged_rather_than_merely_non_straight() {
        let m = model("attention");
        let horizon = forecast_horizon(&m, 1400.0);
        let (to_x, to_y) = plot_mapping(&m, horizon);
        let lines = as_run_polylines(&m, 1400.0, 900, &to_x, &to_y);

        for arm in Arm::ALL {
            let pts = &lines[arm_index(arm)];
            // Peak-to-trough displacement from a straight chord, in points. The chord
            // is the honest curve, which over this window is straight to well under a
            // point.
            let deviations: Vec<f32> = pts
                .iter()
                .enumerate()
                .map(|(n, p)| {
                    let s = 1400.0 * n as f64 / pts.len() as f64;
                    p.y - to_y(m.noisy_cumulative_seconds(arm, s))
                })
                .collect();
            let lo = deviations.iter().cloned().fold(f32::INFINITY, f32::min);
            let hi = deviations.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            assert!(
                hi - lo > 1.0,
                "{}: the drawn line deviates by only {:.3}pt peak to peak, which is the \
                 invisible amplitude this layer exists to replace",
                arm.key(),
                hi - lo
            );
            assert!(
                hi - lo <= 2.0 * (COMMON_JITTER_POINTS + DIFFERENTIAL_JITTER_POINTS) + 0.01,
                "{}: the drawn line deviates {:.3}pt peak to peak, past the bound the \
                 decoration is allowed",
                arm.key(),
                hi - lo
            );
        }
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
            SeriesRequest { from: 0.0, to: 1000.0, count: 64 },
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
        let empty = SeriesRequest { from: 0.0, to: 0.0, count: 64 };
        let reversed = SeriesRequest { from: 100.0, to: 10.0, count: 64 };
        assert!(sample_series(&m, Arm::Blaze, empty, &f, &f).is_empty());
        assert!(sample_series(&m, Arm::Blaze, reversed, &f, &f).is_empty());

        // The drawn side of the same guard: a run that has not started yet, or one
        // asked for backwards, produces no line rather than a panic.
        let horizon = forecast_horizon(&m, 0.0);
        let (to_x, to_y) = plot_mapping(&m, horizon);
        for upto in [0.0, -50.0] {
            let lines = as_run_polylines(&m, upto, 128, &to_x, &to_y);
            assert!(lines.iter().all(|l| l.is_empty()), "a line was drawn before step 0");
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
        let (from, to) = (600.0, 1400.0); // wholly past the settle knot at 446
        let horizon = forecast_horizon(&m, to);
        let (to_x, to_y) = plot_mapping(&m, horizon);

        let slope_run = |points: &[Pos2]| -> Vec<f32> {
            points
                .iter()
                .filter(|p| p.x >= to_x(from) && p.x <= to_x(to - 40.0))
                .collect::<Vec<_>>()
                .windows(2)
                .map(|w| (w[1].y - w[0].y) / (w[1].x - w[0].x))
                .collect()
        };

        let exact_points = sample_series(
            &m,
            Arm::Blaze,
            SeriesRequest { from, to, count: 400 },
            &to_x,
            &to_y,
        );
        let drawn_points = as_run_polylines(&m, to, 900, &to_x, &to_y);

        // Measured relative to the slope itself. An absolute epsilon here has to be
        // below f32 resolution to mean "straight", and it is not: the exact line's
        // slopes are seconds-per-step around 0.042 computed on f32 y values near 80,
        // so they disagree in the seventh decimal place purely from rounding. The
        // ratio is the property that actually distinguishes a ruler from a walk.
        let spread = |s: &[f32]| {
            let lo = s.iter().cloned().fold(f32::INFINITY, f32::min);
            let hi = s.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mean: f32 = s.iter().sum::<f32>() / s.len() as f32;
            ((hi - lo) / mean).abs()
        };

        let exact = slope_run(&exact_points);
        assert!(
            spread(&exact) < 1e-3,
            "the exact line was not straight over a segment with no knot: its slope varied by {:.6}%",
            spread(&exact) * 100.0
        );

        let drawn = slope_run(&drawn_points[arm_index(Arm::Blaze)]);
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
    fn the_drawn_line_is_textured_rather_than_relocated() {
        // Jagged must mean textured, not moved. If the drawn line drifted a visible
        // distance from the model, the chart would disagree with the clock beside it
        // and the crossover marker would sit off its own line. The bound is in points
        // rather than seconds because that is the space the decoration is capped in.
        let m = model("attention");
        let horizon = forecast_horizon(&m, 2000.0);
        let (to_x, to_y) = plot_mapping(&m, horizon);
        let lines = as_run_polylines(&m, 2000.0, 400, &to_x, &to_y);
        for arm in Arm::ALL {
            let points = &lines[arm_index(arm)];
            for (n, p) in points.iter().enumerate() {
                let s = 2000.0 * n as f64 / points.len() as f64;
                let exact = to_y(m.cumulative_seconds(arm, s));
                assert!(
                    (p.y - exact).abs() <= COMMON_JITTER_POINTS + DIFFERENTIAL_JITTER_POINTS + 0.5,
                    "{} left the model by {:.3}pt at step {s:.0}, past what \
                     the decoration is allowed",
                    arm.key(),
                    (p.y - exact).abs()
                );
            }
        }
    }
}
