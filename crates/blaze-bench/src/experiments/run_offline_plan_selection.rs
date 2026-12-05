//! Offline exhaustive/sampled selection and reproduction of known conclusions.

use crate::format_bench_terminal_output as ui;
use crate::run_workload_through_burn::BurnWorkloadRunner;
use blaze_core::{SelectionBudget, describe_plan_outcome, select_best_plan};
use blaze_workloads::burn::prelude::Device;
use blaze_workloads::forward::{Architecture, WorkloadConfig, build_forward_workload};

pub struct ExpectedOutcome {
    pub architecture: Architecture,
    pub config: WorkloadConfig,
    pub expected_kind: &'static str,
    pub note: &'static str,
}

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
        ExpectedOutcome {
            architecture: Architecture::SqueezeExcitation,
            config: WorkloadConfig {
                width: 32,
                depth: 4,
                channels: 32,
                ..Default::default()
            },
            expected_kind: "full fusion",
            note: "fusion worth 6.95% (band 0.67%); built as intermediate candidate and falsified",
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
            note: "fusion worth 6.54% (band 0.84%); intermediate sat flat at +0.04%",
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
            note: "fusion worth 10.58% (band 0.31%); landed where research predicted",
        },
    ]
}

pub fn run_one(
    architecture: Architecture,
    config: &WorkloadConfig,
    budget: &SelectionBudget,
    device: &Device,
) -> blaze_core::SelectionReport {
    let workload = build_forward_workload(architecture, config, device);
    let mut runner = BurnWorkloadRunner::new(device.clone(), workload);
    select_best_plan(&mut runner, budget)
}

pub fn reproduce_known_conclusions(budget: &SelectionBudget, device: &Device) {
    ui::section("Offline selection — reproducing known forward-only conclusions");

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
        println!(
            "  expected: {}   — {}",
            expected.expected_kind, expected.note
        );
        ui::rule();

        let report = run_one(expected.architecture, &expected.config, budget, device);
        print!("{}", describe_plan_outcome::render(&report));

        let chose = match report.winner_kind {
            Some(k) => k.label(),
            None => "full fusion",
        };
        if chose == expected.expected_kind {
            agreements += 1;
            ui::ok(&format!("AGREES with expected result ({chose})"));
        } else {
            ui::fail(&format!(
                "DISAGREES — planner chose {chose}, expected {}",
                expected.expected_kind
            ));
        }
    }

    println!();
    ui::rule();
    if agreements == total {
        ui::ok(&format!(
            "All {total} conclusions reproduced through blaze-core."
        ));
    } else {
        ui::warn(&format!(
            "{agreements} of {total} reproduced. Disagreements listed above."
        ));
    }
}
