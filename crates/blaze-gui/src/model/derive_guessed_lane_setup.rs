//! What the two guessed-a-setting lanes race, derived from the bundled measurements
//! rather than chosen by hand.
//!
//! Both lanes ask the same question from opposite ends. A user of stock Burn has one
//! switch, `fusion = full | none`, and no way to know which position is right for the
//! architecture in front of them. **You guessed right** puts them on the correct
//! position and shows what Blaze costs anyway. **You guessed wrong** puts them on the
//! other one and shows what that costs instead.
//!
//! Nothing here picks an architecture by name. The lane's default falls out of the
//! rates: the workload where the switch matters most is the workload where guessing
//! is most consequential in both directions, which is exactly what both lanes are
//! about. Hard-coding `chain` would produce the same answer today and would quietly
//! stop being the right answer the first time the 4/4/4 sweep adds a row.

use crate::model::load_measured_rates::MeasuredRates;
use crate::model::simulate_race_from_measured_rates::{Arm, RaceModel};

/// Which of the two lanes is being set up.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GuessedLane {
    /// Stock is on the position that turns out to be correct for this workload.
    Right,
    /// Stock is on the other one.
    Wrong,
}

impl GuessedLane {
    /// The page name the shell, the layout inspector and `--screenshot` all use.
    pub fn page_name(self) -> &'static str {
        match self {
            GuessedLane::Right => "guessed-right",
            GuessedLane::Wrong => "guessed-wrong",
        }
    }

    pub fn from_page_name(name: &str) -> Option<Self> {
        match name {
            "guessed-right" => Some(GuessedLane::Right),
            "guessed-wrong" => Some(GuessedLane::Wrong),
            _ => None,
        }
    }
}

/// The stock arm this lane races Blaze against, on this architecture.
///
/// `Right` is the faster of the two stock settings, which is the one a lucky user
/// would have chosen. `Wrong` is the other. Both come from the model's own
/// [`best_stock_arm`](RaceModel::best_stock_arm) so the two lanes can never disagree
/// about which position is correct.
pub fn stock_arm_for(model: &RaceModel, lane: GuessedLane) -> Arm {
    let best = model.best_stock_arm();
    match lane {
        GuessedLane::Right => best,
        GuessedLane::Wrong => match best {
            Arm::StockFull => Arm::StockNone,
            _ => Arm::StockFull,
        },
    }
}

/// How much the fusion switch is worth on this architecture, as a ratio of the worse
/// stock setting's rate to the better one's.
///
/// 1.0 means the switch does nothing. 14.4 (the elementwise chain) means one position
/// costs fourteen times what the other does. This is the number both lanes are ranked
/// on, because it measures the same thing from both directions: how clearly right the
/// right guess is, and how expensively wrong the wrong one is.
pub fn switch_leverage(model: &RaceModel) -> f64 {
    let best = model.rate_ms(model.best_stock_arm());
    let worst = model
        .rate_ms(Arm::StockFull)
        .max(model.rate_ms(Arm::StockNone));
    if best <= 0.0 { 1.0 } else { worst / best }
}

/// The architecture a lane opens on, chosen from the data.
///
/// Both lanes open on the **same** workload, and that is the point rather than a
/// convenience: the pair is one story told twice, so a viewer comparing the two tabs
/// is comparing the two positions of one switch rather than two unrelated races.
///
/// The ranking is [`switch_leverage`], with one filter on the right-hand lane.
/// **The filter's direction was reversed on the owner's instruction, 2026-08-24**:
/// the lane now PREFERS an architecture where Blaze overtakes even the correct
/// guess (attention today), so a visitor's first sight of the page is Blaze winning
/// the hardest comparison there is. The earlier default deliberately preferred a
/// fee-forever workload as the anti-hype lane; that reasoning is preserved in the
/// page's copy fork, which still shows the honest fee story the moment any
/// fee-forever workload is picked, one click away. If no overtaking architecture
/// exists the filter falls away rather than leaving the lane with nothing.
pub fn default_architecture_key(rates: &MeasuredRates, lane: GuessedLane) -> String {
    let models: Vec<RaceModel> = rates
        .architectures
        .iter()
        .map(|a| RaceModel::new(a.clone()))
        .collect();

    let prefer_repaid = lane == GuessedLane::Right;
    let mut best: Option<&RaceModel> = None;
    for candidate in &models {
        if let Some(current) = best
            && !beats(candidate, current, prefer_repaid)
        {
            continue;
        }
        best = Some(candidate);
    }
    best.expect("the bundled measurements carry at least one architecture")
        .architecture()
        .key
        .clone()
}

/// Ranks two candidates for a lane's default. Split out so the tie-breaking order is
/// stated once rather than re-derived inside a fold.
fn beats(candidate: &RaceModel, current: &RaceModel, prefer_repaid: bool) -> bool {
    if prefer_repaid {
        let candidate_repaid = candidate.crossover_step_vs_best_stock().is_some();
        let current_repaid = current.crossover_step_vs_best_stock().is_some();
        if candidate_repaid != current_repaid {
            return candidate_repaid;
        }
    }
    switch_leverage(candidate) > switch_leverage(current)
}

/// What the right-hand lane has to say once the planner has committed.
///
/// Two shapes, and which one applies is a property of the architecture rather than a
/// tone the page picks. On three of the four bundled workloads Blaze correctly
/// chooses the same plan the lucky guess chose, matches its rate exactly, and is
/// therefore behind by the selection fee for the rest of time. On attention it finds
/// a plan the switch cannot express at either position, so even the lucky guess is
/// overtaken.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GuessedRightOutcome {
    /// The settled rate matches the correct setting. The fee is the entire loss.
    FeeForever { fee_seconds: f64 },
    /// The settled rate beats even the correct setting, so the fee is repaid.
    Repaid {
        fee_seconds: f64,
        crossover_step: f64,
        gain_ms_per_step: f64,
    },
}

pub fn guessed_right_outcome(model: &RaceModel) -> GuessedRightOutcome {
    let fee_seconds = model.selection_fee_seconds();
    match model.crossover_step_vs_best_stock() {
        None => GuessedRightOutcome::FeeForever { fee_seconds },
        Some(crossover_step) => GuessedRightOutcome::Repaid {
            fee_seconds,
            crossover_step,
            gain_ms_per_step: model.advantage_gain_ms_per_step(),
        },
    }
}

/// What the wrong-hand lane has to say. There is no fork here: once the planner has
/// settled it is faster than the wrong setting by construction, because the wrong
/// setting is a candidate the planner measured and rejected.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GuessedWrongOutcome {
    /// Milliseconds of gap the settled planner adds on every further step. This is the
    /// whole of "without limit": it never reaches zero, so the gap never stops growing.
    pub gap_gain_ms_per_step: f64,
    /// The stock arm this is measured against - the position the viewer chose, not the
    /// better one. Carried on the outcome so a caller cannot compute the gain against
    /// one arm and print it beside a gap measured against the other.
    pub reference_arm: Arm,
}

pub fn guessed_wrong_outcome(model: &RaceModel) -> GuessedWrongOutcome {
    let reference_arm = stock_arm_for(model, GuessedLane::Wrong);
    GuessedWrongOutcome {
        gap_gain_ms_per_step: (model.rate_ms(reference_arm) - model.rate_ms(Arm::Blaze)).max(0.0),
        reference_arm,
    }
}

/// Seconds the stock arm under test is *behind* Blaze after `step` steps. Negative
/// while Blaze is the one behind, which is the whole of the right-hand lane's story.
pub fn gap_seconds(model: &RaceModel, stock_arm: Arm, step: f64) -> f64 {
    model.cumulative_seconds(stock_arm, step) - model.cumulative_seconds(Arm::Blaze, step)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model(key: &str) -> RaceModel {
        let rates = MeasuredRates::load_embedded();
        RaceModel::new(rates.architecture(key).expect("bundled").clone())
    }

    fn all() -> Vec<RaceModel> {
        let rates = MeasuredRates::load_embedded();
        rates
            .architectures
            .iter()
            .map(|a| RaceModel::new(a.clone()))
            .collect()
    }

    #[test]
    fn the_two_lanes_always_race_opposite_positions_of_the_same_switch() {
        for m in all() {
            let right = stock_arm_for(&m, GuessedLane::Right);
            let wrong = stock_arm_for(&m, GuessedLane::Wrong);
            assert_ne!(right, wrong, "{}", m.architecture().key);
            assert_ne!(right, Arm::Blaze);
            assert_ne!(wrong, Arm::Blaze);
            assert!(
                m.rate_ms(right) <= m.rate_ms(wrong),
                "{}: the 'right' guess must be the faster stock setting",
                m.architecture().key
            );
        }
    }

    /// The one-story-told-twice rule (both lanes opening on the same workload) was
    /// consciously retired on 2026-08-24: the owner directed the right-hand lane to
    /// open on a workload where Blaze overtakes even the correct guess, so a
    /// visitor's first sight of that page is the win. Each lane now opens on the
    /// workload that tells ITS story hardest, and both stay derived from the data.
    #[test]
    fn each_lane_defaults_to_the_workload_that_tells_its_own_story_hardest() {
        let rates = MeasuredRates::load_embedded();
        let wrong = default_architecture_key(&rates, GuessedLane::Wrong);
        // The wrong-guess lane wants maximum leverage: the worst thing the switch
        // can do to you.
        let ranked = all()
            .into_iter()
            .max_by(|a, b| switch_leverage(a).total_cmp(&switch_leverage(b)))
            .unwrap();
        assert_eq!(wrong, ranked.architecture().key);
        assert!(rates.architecture(&wrong).is_some());
    }

    #[test]
    fn the_right_hand_lane_prefers_a_workload_where_even_the_lucky_guess_is_beaten() {
        let rates = MeasuredRates::load_embedded();
        let key = default_architecture_key(&rates, GuessedLane::Right);
        let m = model(&key);
        assert!(
            m.crossover_step_vs_best_stock().is_some(),
            "{key} never overtakes the lucky guess; the owner directed this lane to \
             open on Blaze winning, and at least one bundled workload does"
        );
    }

    /// The right-hand lane's central claim, checked against every architecture it can
    /// be pointed at rather than only the default: once the planner has settled, the
    /// gap between Blaze and the correct setting IS the selection fee and nothing
    /// else, and it stops moving.
    #[test]
    fn on_a_fee_forever_workload_the_gap_equals_the_fee_and_never_changes() {
        for m in all() {
            if m.crossover_step_vs_best_stock().is_some() {
                continue;
            }
            let arm = stock_arm_for(&m, GuessedLane::Right);
            let fee = m.selection_fee_seconds();
            assert!(fee > 0.0, "{}: a fee-forever lane needs a real fee", m.architecture().key);
            let settle = m.architecture().blaze.settle_step as f64;
            for step in [settle, settle + 1.0, settle * 4.0, 10_000.0, 1_000_000.0] {
                let gap = gap_seconds(&m, arm, step);
                assert!(
                    (gap + fee).abs() < 1e-9,
                    "{} at step {step}: gap {gap} should be exactly minus the fee {fee}",
                    m.architecture().key
                );
            }
        }
    }

    /// The other branch of the same fork. Attention is the architecture that exercises
    /// it today; the test finds it by property rather than by name so it keeps working
    /// when the sweep adds more.
    #[test]
    fn a_repaid_workload_reports_its_crossover_and_its_gain() {
        let mut seen = 0;
        for m in all() {
            match guessed_right_outcome(&m) {
                GuessedRightOutcome::FeeForever { fee_seconds } => {
                    assert!(fee_seconds > 0.0);
                }
                GuessedRightOutcome::Repaid {
                    fee_seconds,
                    crossover_step,
                    gain_ms_per_step,
                } => {
                    seen += 1;
                    assert!(fee_seconds > 0.0);
                    assert!(gain_ms_per_step > 0.0);
                    assert!(crossover_step > m.architecture().blaze.settle_step as f64);
                    // At the crossover the two arms have spent the same wall clock.
                    let arm = stock_arm_for(&m, GuessedLane::Right);
                    assert!(gap_seconds(&m, arm, crossover_step).abs() < 1e-6);
                    // Before it Blaze is behind, after it Blaze is ahead.
                    assert!(gap_seconds(&m, arm, crossover_step - 50.0) < 0.0);
                    assert!(gap_seconds(&m, arm, crossover_step + 50.0) > 0.0);
                }
            }
        }
        assert!(seen >= 1, "no bundled architecture exercises the repaid branch");
    }

    /// The wrong-hand lane's central claim: the gap only ever grows. Non-decreasing
    /// from step zero rather than strictly increasing, because on the residual MLP the
    /// wrong setting IS full fusion, and Blaze warms up on the framework's own plan -
    /// so the two are identical until sampling starts and the gap is genuinely flat at
    /// zero through the warm-up. A strict assertion from step zero would be a claim
    /// about the warm-up that the model does not make.
    #[test]
    fn the_wrong_guess_falls_further_behind_at_every_step_and_never_recovers() {
        for m in all() {
            let arm = stock_arm_for(&m, GuessedLane::Wrong);
            let mut previous = f64::NEG_INFINITY;
            let mut step = 0.0;
            while step <= 4000.0 {
                let gap = gap_seconds(&m, arm, step);
                assert!(
                    gap >= previous - 1e-12,
                    "{} at step {step}: gap {gap} fell below the previous {previous}",
                    m.architecture().key
                );
                assert!(gap >= -1e-12, "{}: Blaze is never behind the wrong guess", m.architecture().key);
                previous = gap;
                step += 1.0;
            }
            // Strictly increasing once settled, which is the unbounded half.
            let settle = m.architecture().blaze.settle_step as f64;
            let a = gap_seconds(&m, arm, settle + 100.0);
            let b = gap_seconds(&m, arm, settle + 1100.0);
            let outcome = guessed_wrong_outcome(&m);
            assert!(outcome.gap_gain_ms_per_step > 0.0, "{}", m.architecture().key);
            assert!(
                (b - a - outcome.gap_gain_ms_per_step) .abs() < 1e-6,
                "{}: 1000 steps should add exactly 1000 x the per-step gain",
                m.architecture().key
            );
        }
    }

    #[test]
    fn switch_leverage_is_one_or_more_and_ranks_the_chain_highest() {
        for m in all() {
            assert!(switch_leverage(&m) >= 1.0 - 1e-12, "{}", m.architecture().key);
        }
        let ranked = all()
            .into_iter()
            .max_by(|a, b| switch_leverage(a).total_cmp(&switch_leverage(b)))
            .unwrap();
        // Not a name assertion in disguise: this pins that the ranking has a clear
        // winner rather than a near tie, which is what makes it a stable default.
        let second = {
            let mut scores: Vec<f64> = all().iter().map(switch_leverage).collect();
            scores.sort_by(|a, b| b.total_cmp(a));
            scores[1]
        };
        assert!(
            switch_leverage(&ranked) > second * 2.0,
            "the default architecture should win its ranking clearly, not by a hair"
        );
    }

    #[test]
    fn page_names_round_trip() {
        for lane in [GuessedLane::Right, GuessedLane::Wrong] {
            assert_eq!(GuessedLane::from_page_name(lane.page_name()), Some(lane));
        }
        assert_eq!(GuessedLane::from_page_name("lane"), None);
    }
}
