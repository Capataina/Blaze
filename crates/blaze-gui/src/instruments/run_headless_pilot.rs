//! The headless pilot: the same race, printed instead of drawn.
//!
//! This exists so that an agent can verify exactly what a viewer sees. It calls the
//! same `RaceModel` the cockpit calls, at the same log cadence, and drains the same
//! event stream, so a divergence between the two would be a bug in one caller
//! rather than two implementations disagreeing.
//!
//! Output is JSON Lines: one self-describing object per line, then a single
//! `"type":"verdict"` object last. Every line is independently parseable, which is
//! what makes `| tail -1 | jq` a usable check.

use crate::model::derive_guessed_lane_setup::{
    GuessedLane, GuessedRightOutcome, gap_seconds, guessed_right_outcome, stock_arm_for,
};
use crate::model::load_measured_rates::MeasuredRates;
use crate::model::simulate_race_from_measured_rates::{Arm, LOG_EVERY_STEPS, RaceModel};

/// Runs `steps` simulated steps of one architecture and prints the stream.
///
/// `lane` is the viewer-facing page this run stands for. The three-arm stream is the
/// same whichever lane asked for it - the arithmetic does not change - but the two
/// guessed-a-setting lanes each single out ONE stock arm and make their whole claim
/// about the gap against that arm alone. Without this the verdict reported the gap
/// against the *best* stock arm on both pages, which is the right reference on one of
/// them and silently the wrong one on the other. Passing the lane is what makes
/// `--lane guessed-wrong` a check on what that page actually draws.
///
/// Returns the process exit code: 0 on success, 2 when the architecture is unknown.
pub fn run(arch_key: &str, steps: u64, lane: Option<GuessedLane>) -> i32 {
    let rates = MeasuredRates::load_embedded();
    let Some(arch) = rates.architecture(arch_key) else {
        eprintln!(
            "unknown architecture {arch_key:?}. Known: {}",
            rates.keys().join(", ")
        );
        return 2;
    };
    let model = RaceModel::new(arch.clone());
    let p = &rates.provenance;

    println!(
        "{}",
        serde_json::json!({
            "type": "run",
            "architecture": arch.key,
            "label": arch.label,
            "shape": arch.shape,
            "steps": steps,
            "simulated": true,
            "provenance": {
                "machine": p.machine,
                "burn_rev": p.burn_rev,
                "burn_version": p.burn_version,
                "measured": p.measured,
            },
            "rates_ms_per_step": {
                "stock_full": arch.stock_full_ms,
                "stock_none": arch.stock_none_ms,
                "blaze_sampling_avg": arch.blaze.sampling_avg_ms,
                "blaze_settled": arch.blaze.settled_ms,
            },
            // The band is measured; the wobble drawn inside it is synthesised. Both
            // halves of that sentence travel with the stream, because a consumer of
            // this JSON has no other way to tell which of the two it is reading.
            "noise_band_pct": {
                "stock_full": arch.noise_band_pct.stock_full,
                "stock_none": arch.noise_band_pct.stock_none,
                "blaze": arch.noise_band_pct.blaze,
                "note": p.noise_note,
            },
            "planner": {
                "warm_end_step": arch.blaze.warm_end_step,
                "settle_step": arch.blaze.settle_step,
                "decision": arch.blaze.decision,
                "winning_cut_label": arch.blaze.winning_cut_label,
            }
        })
    );

    // Walk the run in the same windows the cockpit uses, so events land between the
    // same pairs of log lines in both modes.
    let mut cursor: u64 = 0;
    while cursor < steps {
        let next = (cursor + LOG_EVERY_STEPS).min(steps);
        for event in model.events_between(cursor as f64, next as f64) {
            println!(
                "{}",
                serde_json::json!({
                    "type": "planner_event",
                    "step": event.step,
                    "kind": event.kind.key(),
                    "milestone": event.kind.is_milestone(),
                    "text": event.text,
                })
            );
        }
        for arm in Arm::ALL {
            let line = model.log_line(arm, next);
            println!(
                "{}",
                serde_json::json!({
                    "type": "sample",
                    "step": next,
                    "arm": arm.key(),
                    "step_ms": round6(line.step_ms),
                    "step_ms_exact": round6(model.step_ms(arm, next as f64)),
                    "cumulative_s": round6(model.cumulative_seconds(arm, next as f64)),
                    // What the chart actually plots, so the jagged line is checkable
                    // from here rather than only by looking at it. The pair of fields
                    // is the point: `cumulative_s` is the arithmetic and this is the
                    // drawing, and they must stay close.
                    "cumulative_drawn_s": round6(model.noisy_cumulative_seconds(arm, next as f64)),
                    "loss": round6(line.loss),
                    "accuracy": round6(line.accuracy),
                    "rendered": line.render(),
                })
            );
        }
        cursor = next;
    }

    let final_step = steps as f64;
    let best_stock = model.best_stock_arm();
    let crossover = model.crossover_step_vs_best_stock();
    // Null on the headline lane, which has no single reference arm by design.
    let lane_view = lane.map(|lane| {
        let arm = stock_arm_for(&model, lane);
        let repaid = match guessed_right_outcome(&model) {
            GuessedRightOutcome::FeeForever { .. } => None,
            GuessedRightOutcome::Repaid { crossover_step, .. } => Some(crossover_step.ceil() as u64),
        };
        serde_json::json!({
            "lane": lane.page_name(),
            "reference_arm": arm.key(),
            // Seconds the reference arm is BEHIND Blaze. Negative on the
            // guessed-right lane, where the gap is the selection fee; positive and
            // growing on the guessed-wrong lane.
            "gap_s": round6(gap_seconds(&model, arm, final_step)),
            "gap_s_at_half": round6(gap_seconds(&model, arm, final_step / 2.0)),
            "gap_gain_ms_per_step": round6(
                (model.rate_ms(arm) - model.rate_ms(Arm::Blaze)).max(0.0),
            ),
            "selection_fee_vs_reference_s": round6(model.selection_fee_seconds_vs(arm)),
            // What the right-hand lane's copy forks on. Null when the fee is never
            // repaid against the correct setting, which is the fee-forever case.
            "fee_repaid_at_step": repaid,
        })
    });
    println!(
        "{}",
        serde_json::json!({
            "type": "verdict",
            "architecture": arch.key,
            "steps": steps,
            "totals_s": {
                "stock_full": round6(model.cumulative_seconds(Arm::StockFull, final_step)),
                "stock_none": round6(model.cumulative_seconds(Arm::StockNone, final_step)),
                "blaze": round6(model.cumulative_seconds(Arm::Blaze, final_step)),
            },
            "best_stock_arm": best_stock.key(),
            "leader": model.leader(final_step).key(),
            "selection_fee_s": round6(model.selection_fee_seconds()),
            // Null rather than a number when the settled rate merely matches the best
            // stock rate: there is no crossover to report and inventing one would lie.
            "crossover_step": crossover.map(|n| n.ceil() as u64),
            "advantage_s_vs_best_stock": round6(model.advantage_seconds(final_step)),
            "advantage_gain_ms_per_step": round6(model.advantage_gain_ms_per_step()),
            "loss_identical_across_arms": loss_is_identical_across_arms(&model, steps),
            "verdict": model.verdict_sentence(final_step),
            "lane_view": lane_view,
        })
    );
    0
}

/// Checked rather than asserted in the copy: the app claims everywhere that fusion
/// changes time and never mathematics, so the headless run proves it each time.
fn loss_is_identical_across_arms(model: &RaceModel, steps: u64) -> bool {
    let mut step = 0;
    while step <= steps {
        let first = model.log_line(Arm::StockFull, step);
        for arm in [Arm::StockNone, Arm::Blaze] {
            let other = model.log_line(arm, step);
            if other.loss != first.loss || other.accuracy != first.accuracy {
                return false;
            }
        }
        step += LOG_EVERY_STEPS;
    }
    true
}

/// Keeps the JSON readable without pretending to a precision the model does not have.
fn round6(v: f64) -> f64 {
    (v * 1e6).round() / 1e6
}
