//! Projects the race to a long training horizon, arithmetically.
//!
//! The branch-2 table is reported at 1200 steps because that is where it was
//! measured, and at that horizon a one-off selection fee reads as several per cent.
//! Nobody trains for 1200 steps. At a working day of training the same fee is a
//! rounding error, and that is the honest picture of what adaptive selection costs
//! a real run — so the landing page presents the comparison at this horizon,
//! computed from the measured rates through the same piecewise-linear model the
//! crossover maths already uses, and labelled as computed rather than run.
//!
//! Nothing here is new measurement: `RaceModel::cumulative_seconds` is exact
//! arithmetic over the bundled rates, and the horizon only chooses the step count
//! it is evaluated at.

use crate::model::load_measured_rates::MeasuredRates;
use crate::model::simulate_race_from_measured_rates::{Arm, RaceModel};

/// The presented horizon: a twelve-hour training day.
pub const HORIZON_HOURS: f64 = 12.0;

/// How many steps the given arm completes in [`HORIZON_HOURS`] of wall clock.
pub fn steps_at_horizon(model: &RaceModel, arm: Arm) -> f64 {
    (HORIZON_HOURS * 3600.0 * 1000.0 / model.rate_ms(arm)).floor()
}

/// One architecture's projection against a chosen reference arm at the horizon.
pub struct HorizonProjection {
    /// Positive: Blaze finishes the same steps sooner than the reference arm.
    pub percent: f64,
    pub blaze_seconds: f64,
    pub reference_seconds: f64,
    pub steps: f64,
}

/// The projection against `reference`: both arms run the step count the REFERENCE
/// completes in twelve hours, so the question is "the same work, who finished it
/// sooner", not "who did more work in the same time" — the former is what a
/// percentage between two totals actually means.
pub fn project_against(model: &RaceModel, reference: Arm) -> HorizonProjection {
    let steps = steps_at_horizon(model, reference);
    let reference_seconds = model.cumulative_seconds(reference, steps);
    let blaze_seconds = model.cumulative_seconds(Arm::Blaze, steps);
    HorizonProjection {
        percent: (reference_seconds - blaze_seconds) / reference_seconds * 100.0,
        blaze_seconds,
        reference_seconds,
        steps,
    }
}

/// The worst stock arm — the setting a user who guessed wrong is stuck with.
pub fn worst_stock_arm(model: &RaceModel) -> Arm {
    match model.best_stock_arm() {
        Arm::StockFull => Arm::StockNone,
        _ => Arm::StockFull,
    }
}

// `format_horizon_percent` used to live here. Its reasoning — that precision should
// scale DOWN as a figure shrinks, so a fee worn to hundredths of a per cent stays
// visible rather than being rounded up into a lie — was the best of the app's three
// signed-percent formatters, and it is the rule
// `format_measurements::signed_percent` now applies everywhere. The function is gone
// rather than kept as a wrapper: two names for one policy is how the three copies
// happened in the first place.

/// Reads the rates file and yields one projection per architecture for each column
/// of the landing page's two-column comparison. `MeasuredRates` owns the iteration
/// order, so the two columns cannot disagree about it.
pub fn projections(
    rates: &MeasuredRates,
    reference_of: impl Fn(&RaceModel) -> Arm,
) -> Vec<(String, HorizonProjection)> {
    rates
        .architectures
        .iter()
        .map(|arch| {
            let model = RaceModel::new(arch.clone());
            let reference = reference_of(&model);
            (arch.label.clone(), project_against(&model, reference))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn models() -> Vec<(String, RaceModel)> {
        MeasuredRates::load_embedded()
            .architectures
            .iter()
            .map(|a| (a.key.clone(), RaceModel::new(a.clone())))
            .collect()
    }

    /// The whole point of the horizon: against a correct guess, every fee-only loss
    /// shrinks below a tenth of a per cent, because a one-off fee is amortised over
    /// a working day of steps.
    #[test]
    fn against_a_correct_guess_every_fee_only_loss_is_under_a_tenth_of_a_percent() {
        for (key, model) in models() {
            let p = project_against(&model, model.best_stock_arm());
            if p.percent < 0.0 {
                assert!(
                    p.percent > -0.1,
                    "{key}: a fee-only loss should amortise to noise at 12h, got {:.4}%",
                    p.percent
                );
            }
        }
    }

    /// Against the wrong guess the numbers are enormous and stay enormous — the
    /// horizon does not shrink a per-step rate difference, only a one-off fee.
    #[test]
    fn against_the_wrong_guess_the_gap_is_rate_shaped_and_stays_large() {
        for (key, model) in models() {
            let p = project_against(&model, worst_stock_arm(&model));
            assert!(
                p.percent > 4.0,
                "{key}: against the worst setting Blaze should win by whole percents, got {:.3}%",
                p.percent
            );
        }
    }

    /// Attention beats even the correct guess at the horizon, because its winning
    /// plan is one no stock setting can express — the crossover at step 673 is far
    /// inside a twelve-hour run.
    #[test]
    fn attention_beats_even_the_correct_guess_at_the_horizon() {
        let (_, model) = models().into_iter().find(|(k, _)| k == "attention").unwrap();
        let p = project_against(&model, model.best_stock_arm());
        assert!(p.percent > 1.0, "got {:.3}%", p.percent);
    }

    /// The projection is arithmetic over the same model the lanes draw, so the fee
    /// in absolute seconds survives the horizon unchanged: reference minus blaze at
    /// the horizon equals minus the fee wherever no crossover exists.
    #[test]
    fn the_fee_in_absolute_seconds_survives_the_horizon_unchanged() {
        for (key, model) in models() {
            if model.crossover_step_vs(model.best_stock_arm()).is_none() {
                let p = project_against(&model, model.best_stock_arm());
                let fee = model.selection_fee_seconds_vs(model.best_stock_arm());
                let gap = p.blaze_seconds - p.reference_seconds;
                assert!(
                    (gap - fee).abs() < fee.abs().max(0.01) * 0.05 + 0.05,
                    "{key}: horizon gap {gap:.3}s should be the fee {fee:.3}s"
                );
            }
        }
    }

    /// The property this module used to own its own formatter for. It is asserted
    /// here as well as in `format_measurements` deliberately: this is the module whose
    /// figures get small enough for it to matter, so if the shared policy ever stops
    /// scaling precision downward, the failure should name the caller that cares.
    #[test]
    fn tiny_percentages_format_at_a_precision_their_size_earns() {
        use crate::model::format_measurements::signed_percent;
        assert_eq!(signed_percent(-0.004), "-0.004%");
        assert_eq!(signed_percent(-0.06), "-0.06%");
        assert_eq!(signed_percent(12.34), "+12.3%");
    }
}
