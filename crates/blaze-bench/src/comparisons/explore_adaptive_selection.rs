//! Branch 3 — Blaze alone.
//!
//! No stock Burn here. This branch runs the planner across architectures and
//! reports what it chose and why. It is where every classified conclusion has
//! to reproduce:
//!
//! ```text
//!   attention (b8 s256 d256 ×4)   intermediate, veto b4+b5, −4.2% vs Burn
//!   residual MLP @ width 1025     unfused, −19% vs Burn
//!   elementwise chain             fully fused, unfused +1411%
//!   CNN                           fully fused, unfused +141%
//!   squeeze-excitation            fully fused, unfused +6.95%
//!   group-norm tower              fully fused, unfused +6.54%
//!   depthwise-separable           fully fused, unfused +10.58%
//! ```
//!
//! The first four are v1's hand measurements. The last three arrived with the
//! 2026-08-24 classification sweep and were taken through this branch, so a
//! disagreement on one of those cannot be a hand-run error — it is drift in
//! the rig or in Burn, which is a narrower and more alarming diagnosis.
//!
//! `gemm_epilogue` is deliberately absent. It was measured twice and neither
//! shape produced a settled category, and an entry here is a verdict this
//! branch will fail somebody over.
//!
//! A mismatch means either the hand-run results were wrong or the planner has a
//! bug, and both are worth knowing. This branch therefore states the expected
//! outcome alongside the measured one rather than only reporting what it found
//! — a validation that does not say what it expected is not a validation.

use crate::construct_bench_workloads::{self, WorkloadConfig};
use crate::networks::Architecture;
use crate::render_terminal_output as ui;
use crate::run_workload_through_burn::BurnWorkloadRunner;
use blaze_core::{SelectionBudget, describe_plan_outcome, select_best_plan};
use burn::prelude::*;

/// What v1 measured by hand, so the planner can be checked against it.
pub struct ExpectedOutcome {
    pub architecture: Architecture,
    pub config: WorkloadConfig,
    pub expected_kind: &'static str,
    pub note: &'static str,
}

/// Every classified conclusion, with the shape it was measured at.
pub fn known_conclusions() -> Vec<ExpectedOutcome> {
    vec![
        ExpectedOutcome {
            architecture: Architecture::Attention,
            config: WorkloadConfig {
                batch: 8,
                seq: 256,
                width: 256,
                depth: 4,
                ..Default::default()
            },
            expected_kind: "intermediate",
            note: "hand-measured: veto b4+b5, −4.2% vs Burn, also beats unfused",
        },
        ExpectedOutcome {
            architecture: Architecture::ResidualStack,
            config: WorkloadConfig {
                batch: 256,
                width: 1025,
                depth: 8,
                expansion: 4,
                ..Default::default()
            },
            expected_kind: "no fusion",
            note: "hand-measured: unfused wins by 19% — the alignment cliff at 1025",
        },
        ExpectedOutcome {
            architecture: Architecture::ElementwiseChain,
            config: WorkloadConfig {
                batch: 512,
                width: 4096,
                depth: 48,
                ..Default::default()
            },
            expected_kind: "full fusion",
            note: "hand-measured: fusion worth 1411% — refusing to fuse costs 15×",
        },
        ExpectedOutcome {
            architecture: Architecture::Convolutional,
            config: WorkloadConfig {
                batch: 64,
                width: 64,
                channels: 32,
                depth: 3,
                ..Default::default()
            },
            expected_kind: "full fusion",
            note: "hand-measured: fusion worth 141%; Burn accepts ZERO merges here",
        },
        // The three added by the 2026-08-24 classification sweep. Unlike the
        // four above these were never measured by hand — they were measured
        // through this very branch, so a disagreement here means drift in the
        // rig rather than a hand run being wrong.
        //
        // All three were built as candidates for OTHER categories and landed
        // in full fusion, which is why their notes record the prediction that
        // failed alongside the verdict: an expectation with no memory of what
        // it replaced invites the same candidate being proposed again.
        ExpectedOutcome {
            architecture: Architecture::SqueezeExcitation,
            config: WorkloadConfig {
                width: 32,
                depth: 4,
                channels: 32,
                ..Default::default()
            },
            expected_kind: "full fusion",
            note: "fusion worth 6.95% (band 0.67%); built as an INTERMEDIATE \
                   candidate and falsified on both axes",
        },
        ExpectedOutcome {
            architecture: Architecture::GroupNormTower,
            config: WorkloadConfig {
                width: 64,
                depth: 4,
                channels: 32,
                groups: 8,
                ..Default::default()
            },
            expected_kind: "full fusion",
            note: "fusion worth 6.54% (band 0.84%); the losing intermediate sat \
                   at +0.04%, which is flat rather than merely unproven",
        },
        ExpectedOutcome {
            architecture: Architecture::DepthwiseSeparable,
            config: WorkloadConfig {
                width: 64,
                depth: 6,
                channels: 64,
                ..Default::default()
            },
            expected_kind: "full fusion",
            note: "fusion worth 10.58% (band 0.31%); the one candidate that \
                   landed where the research packet predicted",
        },
    ]
}

/// Run the planner on one architecture and render the full report.
pub fn run_one(
    architecture: Architecture,
    config: &WorkloadConfig,
    budget: &SelectionBudget,
    device: &Device,
) -> blaze_core::SelectionReport {
    let workload = construct_bench_workloads::build(architecture, config, device);
    let mut runner = BurnWorkloadRunner::new(device.clone(), workload);
    select_best_plan(&mut runner, budget)
}

/// Run every known conclusion and check the planner agrees.
pub fn reproduce_known_conclusions(budget: &SelectionBudget, device: &Device) {
    ui::section("Branch 3 — the planner alone, against what v1 measured by hand");

    let mut agreements = 0usize;
    let mut total = 0usize;

    for expected in known_conclusions() {
        total += 1;
        println!();
        ui::rule();
        println!(
            "  {}  ({})",
            expected.architecture.name().to_uppercase(),
            expected.architecture.topology()
        );
        println!("  expected: {}   — {}", expected.expected_kind, expected.note);
        ui::rule();

        let report = run_one(expected.architecture, &expected.config, budget, device);
        print!("{}", describe_plan_outcome::render(&report));

        let chose = match report.winner_kind {
            Some(k) => k.label(),
            // No winner means the framework's own plan held, which is the
            // "full fusion" outcome expressed as an absence.
            None => "full fusion",
        };
        let agrees = chose == expected.expected_kind;
        if agrees {
            agreements += 1;
            ui::ok(&format!("AGREES with the hand-measured result ({chose})"));
        } else {
            ui::fail(&format!(
                "DISAGREES — planner chose {chose}, hand-measured said {}",
                expected.expected_kind
            ));
            println!(
                "    Either the hand-run result was wrong or the planner has a bug."
            );
            println!("    Both are worth knowing; neither should be papered over.");
        }
    }

    println!();
    ui::rule();
    if agreements == total {
        ui::ok(&format!(
            "All {total} hand-measured conclusions reproduced through blaze-core."
        ));
    } else {
        ui::warn(&format!(
            "{agreements} of {total} reproduced. The disagreements are listed above."
        ));
    }
}
