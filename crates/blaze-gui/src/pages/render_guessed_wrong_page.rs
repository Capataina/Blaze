//! **You guessed wrong** - the runaway lane.
//!
//! Stock Burn is on the other position of the fusion switch, the one that is wrong
//! for this workload, and it stays there because nothing in the framework will ever
//! tell it otherwise. Blaze measures both, throws the wrong one out, and from that
//! point saves a fixed number of milliseconds on every remaining step.
//!
//! **The shape is the argument.** The fee is paid once and the saving is paid per
//! step, so the gap is a straight climb with no ceiling: there is no step count at
//! which the wrong setting catches up. That is why this page's second chart carries a
//! dashed projection past the live head with the gap at the horizon written on it -
//! "widens without limit" is an adverb until it is a number at a stated step.
//!
//! **What this lane deliberately does not draw.** There is no crossover marker.
//! Blaze warms up on the framework's own plan, which is at worst as fast as the wrong
//! setting, so it is never behind and there is no crossing to mark. The model's
//! `crossover_step_vs` reports the settle step against a negative fee here, and
//! drawing that would put a diamond on a moment where nothing happened.

use crate::model::derive_guessed_lane_setup::{GuessedLane, default_architecture_key};
use crate::model::load_measured_rates::MeasuredRates;
use crate::pages::render_two_arm_race_lane::{self, GuessedLaneState};
use egui::Ui;

/// The lane's opening state. Deliberately the same architecture the right-hand lane
/// opens on: the pair is one switch shown in both positions, and two different
/// workloads would make it two unrelated races.
pub fn initial_state(rates: &MeasuredRates) -> GuessedLaneState {
    let key = default_architecture_key(rates, GuessedLane::Wrong);
    GuessedLaneState::new(GuessedLane::Wrong, rates, key)
}

pub fn render(
    ui: &mut Ui,
    state: &mut GuessedLaneState,
    rates: &MeasuredRates,
    reduced_motion: bool,
) {
    debug_assert_eq!(state.lane, GuessedLane::Wrong);
    render_two_arm_race_lane::render(ui, state, rates, reduced_motion);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::derive_guessed_lane_setup::{gap_seconds, guessed_wrong_outcome};
    use crate::pages::render_guessed_right_page;
    use crate::model::simulate_race_from_measured_rates::Arm;

    #[test]
    fn the_lane_opens_on_the_incorrect_setting() {
        let rates = MeasuredRates::load_embedded();
        let state = initial_state(&rates);
        assert_eq!(state.lane, GuessedLane::Wrong);
        assert_ne!(state.stock_arm(), state.model().best_stock_arm());
        assert_ne!(state.stock_arm(), Arm::Blaze);
    }

    #[test]
    fn each_lane_opens_on_its_own_stock_arm_of_its_own_story() {
        // The same-workload pairing was retired 2026-08-24 by owner direction: the
        // right lane opens on the overtaking workload, the wrong lane on maximum
        // leverage. What must still hold: each lane races the stock arm its own
        // story needs - the correct setting on the right, the wrong one on the left.
        let rates = MeasuredRates::load_embedded();
        let right = render_guessed_right_page::initial_state(&rates);
        let wrong = initial_state(&rates);
        assert_eq!(right.stock_arm(), right.model().best_stock_arm());
        assert_ne!(wrong.stock_arm(), wrong.model().best_stock_arm());
    }

    /// The claim the page is built to make, on the page's own opening state: the gap
    /// only grows, and it grows by exactly the settled rate difference per step.
    #[test]
    fn the_gap_the_page_draws_grows_without_limit_and_at_a_constant_rate() {
        let rates = MeasuredRates::load_embedded();
        let state = initial_state(&rates);
        let model = state.model();
        let arm = state.stock_arm();
        let outcome = guessed_wrong_outcome(model);
        assert_eq!(outcome.reference_arm, arm);
        assert!(outcome.gap_gain_ms_per_step > 0.0);

        let mut previous = f64::NEG_INFINITY;
        for step in (0..=6000).step_by(25) {
            let gap = gap_seconds(model, arm, step as f64);
            assert!(gap >= previous - 1e-12, "gap fell at step {step}");
            previous = gap;
        }
        // Straight beyond the settle step: 1000 further steps add exactly 1000 times
        // the per-step gain, which is what "no ceiling" means arithmetically.
        let settle = model.architecture().blaze.settle_step as f64;
        let a = gap_seconds(model, arm, settle + 500.0);
        let b = gap_seconds(model, arm, settle + 1500.0);
        assert!((b - a - outcome.gap_gain_ms_per_step).abs() < 1e-6);
        // And there is genuinely no upper bound inside anything a viewer could reach.
        assert!(gap_seconds(model, arm, 1_000_000.0) > gap_seconds(model, arm, 100_000.0));
    }

    /// Blaze is never behind on this lane, which is why the page draws no crossover.
    /// If this ever fails, the page is missing a marker rather than carrying a
    /// spurious one, and the copy about the gap only growing is wrong too.
    #[test]
    fn blaze_is_never_behind_the_wrong_guess_on_any_bundled_workload() {
        let rates = MeasuredRates::load_embedded();
        for key in rates.keys() {
            let state = GuessedLaneState::new(GuessedLane::Wrong, &rates, key.to_string());
            for step in (0..=3000).step_by(10) {
                assert!(
                    gap_seconds(state.model(), state.stock_arm(), step as f64) >= -1e-12,
                    "{key}: Blaze fell behind the wrong guess at step {step}"
                );
            }
        }
    }

    /// The A/B framing: on the default workload the wrong guess is not a rounding
    /// error, it is the whole run. Pinned so a data edit that makes the default
    /// workload's switch nearly free gets a human's attention rather than quietly
    /// turning this lane into a page about nothing.
    #[test]
    fn the_default_workload_makes_the_wrong_guess_visibly_expensive() {
        let rates = MeasuredRates::load_embedded();
        let state = initial_state(&rates);
        let model = state.model();
        let ratio = model.rate_ms(state.stock_arm()) / model.rate_ms(model.best_stock_arm());
        assert!(
            ratio > 2.0,
            "the wrong guess costs only {ratio:.2}x here, which is too small a story for this lane"
        );
    }
}
