//! **You guessed right** - the anti-hype lane.
//!
//! Stock Burn is on the position of the fusion switch that turns out to be correct
//! for this workload, and Blaze is beside it. Blaze cannot win here on the settled
//! rate, and the page does not pretend otherwise: it shows the selection fee as a
//! visible gap, shows the gap going flat rather than closing, and says in words that
//! this is the worst Blaze can ever do.
//!
//! **Why this page exists at all.** A demo that only shows its subject winning is
//! read as a demo, not as a measurement. The project's own record makes the same
//! argument about the branch 2 table: the honest column is the one that makes the
//! other columns believable. This page is that column, rendered.
//!
//! The lane cannot be pointed only at workloads that flatter it, so the copy forks on
//! what the architecture actually does. On three of the four bundled workloads Blaze
//! matches the correct setting exactly and stays behind by the fee forever. On
//! attention it beats even the correct setting, because the plan it finds is one the
//! switch cannot express at either position - and there the page says the fee is
//! repaid, with the step. Both branches are derived, never chosen.

use crate::model::derive_guessed_lane_setup::{GuessedLane, default_architecture_key};
use crate::model::load_measured_rates::MeasuredRates;
use crate::pages::render_two_arm_race_lane::{self, GuessedLaneState};
use egui::Ui;

/// The lane's opening state, with the architecture derived from the rates.
pub fn initial_state(rates: &MeasuredRates) -> GuessedLaneState {
    let key = default_architecture_key(rates, GuessedLane::Right);
    GuessedLaneState::new(GuessedLane::Right, rates, key)
}

pub fn render(
    ui: &mut Ui,
    state: &mut GuessedLaneState,
    rates: &MeasuredRates,
    reduced_motion: bool,
) {
    debug_assert_eq!(state.lane, GuessedLane::Right);
    render_two_arm_race_lane::render(ui, state, rates, reduced_motion);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::derive_guessed_lane_setup::{GuessedRightOutcome, gap_seconds, guessed_right_outcome};
    use crate::model::simulate_race_from_measured_rates::Arm;

    #[test]
    fn the_lane_opens_on_the_correct_setting_rather_than_the_faster_looking_one() {
        let rates = MeasuredRates::load_embedded();
        let state = initial_state(&rates);
        assert_eq!(state.lane, GuessedLane::Right);
        assert_eq!(state.stock_arm(), state.model().best_stock_arm());
    }

    /// The default opens on the OVERTAKING branch now (owner instruction,
    /// 2026-08-24): the gap dives to the fee and then crosses zero at the predicted
    /// step, because the winning plan beats even the correct guess. The fee-forever
    /// flat-gap claim is still checked, on a fee-forever workload reached through
    /// the picker, so both copy branches stay pinned.
    #[test]
    fn the_default_gap_crosses_zero_and_a_fee_forever_pick_settles_onto_the_fee() {
        let rates = MeasuredRates::load_embedded();
        let state = initial_state(&rates);
        let model = state.model();
        let GuessedRightOutcome::Repaid { crossover_step, .. } = guessed_right_outcome(model)
        else {
            panic!("the derived default must be a workload where Blaze overtakes the lucky guess");
        };
        // Behind before the crossover, ahead after it.
        assert!(gap_seconds(model, state.stock_arm(), crossover_step * 0.5) < 0.0);
        assert!(gap_seconds(model, state.stock_arm(), crossover_step * 3.0) > 0.0);

        // The honest-loss branch, on a workload that genuinely never repays.
        let fee_forever = rates
            .architectures
            .iter()
            .map(|a| crate::model::simulate_race_from_measured_rates::RaceModel::new(a.clone()))
            .find(|m| m.crossover_step_vs_best_stock().is_none())
            .expect("at least one bundled workload never repays its fee");
        let fee = fee_forever.selection_fee_seconds_vs(fee_forever.best_stock_arm());
        let settle = fee_forever.architecture().blaze.settle_step as f64;
        for step in [settle, settle + 10.0, 2_000.0, 200_000.0] {
            let gap = gap_seconds(&fee_forever, fee_forever.best_stock_arm(), step);
            assert!(
                (gap + fee).abs() < 1e-9,
                "at step {step} the fee-forever gap is {gap}, not the fee {fee}"
            );
        }
        assert!(
            (fee_forever.rate_ms(Arm::Blaze) - fee_forever.rate_ms(fee_forever.best_stock_arm()))
                .abs()
                < 1e-9,
            "a fee-forever lane requires the settled rate to match the correct setting"
        );
    }

    /// The absolute-terms framing the lane is for. A fee quoted only as a percentage
    /// of a very short run reads as catastrophic; the same fee in seconds reads as
    /// what it is. The page leads with the seconds figure, and this pins that the
    /// figure it leads with is small in the sense the copy claims.
    #[test]
    fn the_fee_is_a_one_off_measured_in_a_fraction_of_a_second_on_the_default_workload() {
        let rates = MeasuredRates::load_embedded();
        let state = initial_state(&rates);
        let fee = state.model().selection_fee_seconds();
        assert!(fee > 0.0, "there is no lane to draw without a real fee");
        assert!(
            fee < 2.0,
            "the default workload's fee is {fee} s, which is no longer a one-off worth calling small"
        );
    }

    #[test]
    fn every_bundled_workload_is_a_legitimate_target_for_this_lane() {
        // The picker offers all four, so all four must produce a coherent page: a
        // stock arm that is not Blaze, and an outcome the copy has a branch for.
        let rates = MeasuredRates::load_embedded();
        for key in rates.keys() {
            let state = GuessedLaneState::new(GuessedLane::Right, &rates, key.to_string());
            assert_ne!(state.stock_arm(), Arm::Blaze);
            match guessed_right_outcome(state.model()) {
                GuessedRightOutcome::FeeForever { fee_seconds } => assert!(fee_seconds > 0.0),
                GuessedRightOutcome::Repaid { crossover_step, .. } => {
                    assert!(crossover_step.is_finite())
                }
            }
        }
    }
}
