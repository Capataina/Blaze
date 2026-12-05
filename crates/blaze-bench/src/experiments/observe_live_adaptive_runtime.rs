//! Live adaptive runtime observation on an ordinary forward loop.

use crate::format_bench_terminal_output as ui;
use crate::run_workload_through_burn::PASSES_PER_ITERATION;
use blaze_burn::{RuntimeContractBinding, VerificationOutcome};
use blaze_core::OutputFingerprint;
use blaze_core::guard::{DeviceIdentity, WorkloadShape};
use blaze_workloads::burn::prelude::Device;
use blaze_workloads::forward::{Architecture, WorkloadConfig, build_forward_workload};
use std::time::Instant;

pub fn run(architecture: Architecture, config: &WorkloadConfig, steps: usize, device: &Device) {
    ui::section("Adaptive runtime — the planner on a loop it does not control");

    let engaged = blaze_burn::engage_if_configured();
    if engaged {
        let binding = RuntimeContractBinding {
            workload_key: format!("forward:{}", architecture.name()),
            shape: WorkloadShape {
                dims: vec![
                    config.batch,
                    config.width,
                    config.depth,
                    config.expansion,
                    config.seq,
                    config.channels,
                    config.se_reduction,
                    config.groups,
                    config.embed,
                    config.experts,
                    config.heads,
                ],
                dtype: "f32".into(),
            },
            device: DeviceIdentity {
                backend: if cfg!(feature = "metal") {
                    "metal".into()
                } else {
                    "cpu".into()
                },
                device: format!("{}-{}", std::env::consts::OS, std::env::consts::ARCH),
            },
        };
        let _ = blaze_burn::bind_runtime_contract(binding);
    }
    ui::kv(
        "planner",
        if engaged {
            "adaptive — engaged"
        } else {
            "static — burn.toml does not request adaptive"
        },
    );
    if !engaged {
        ui::warn("Set `planner = \"adaptive\"` under [fusion] in burn.toml to engage.");
    }
    ui::kv("architecture", architecture.name());
    ui::kv("steps", &steps.to_string());

    let mut workload = build_forward_workload(architecture, config, device);

    let started = Instant::now();
    let mut milestones: Vec<(usize, String)> = Vec::new();
    let mut last_status = None;
    let mut verdicts: Vec<(usize, VerificationOutcome)> = Vec::new();

    for step in 0..steps {
        for _ in 0..PASSES_PER_ITERATION {
            workload.forward();
        }
        device.flush();
        if device.sync().is_err() {
            ui::fail("device sync failed mid-loop — stopping");
            return;
        }

        if blaze_burn::settled_choice_needs_verification() {
            let mut probe = || {
                let (values, row_len) = workload.snapshot();
                OutputFingerprint::of(&values, row_len)
            };
            let outcome = blaze_burn::verify_settled_choice(&mut probe);
            verdicts.push((step, outcome));
        }

        let status = blaze_burn::status();
        if status != last_status {
            if let Some(s) = status {
                milestones.push((step, format!("{s:?}")));
            }
            last_status = status;
        }
    }
    let elapsed = started.elapsed();

    println!();
    ui::kv("loop completed", &format!("{steps} steps in {elapsed:.2?}"));

    if milestones.is_empty() {
        ui::kv("planner state", "never changed (static mode)");
    } else {
        println!();
        println!("  planner progression:");
        for (step, state) in &milestones {
            println!("    step {step:<6} → {state}");
        }
    }

    println!();
    match blaze_burn::describe_choice() {
        Some(choice) => ui::kv("decision", &choice),
        None => ui::kv("decision", "planner not installed"),
    }

    println!();
    match verdicts.last() {
        None => ui::kv(
            "equivalence",
            "not exercised — the planner never settled on a plan of its own",
        ),
        Some((step, outcome)) => match outcome {
            VerificationOutcome::Accepted {
                verdict,
                plans_observed_distinct: true,
            } => ui::kv(
                "equivalence",
                &format!(
                    "VERIFIED at step {step} — {} against Burn's plan, observed distinct",
                    verdict.describe()
                ),
            ),
            VerificationOutcome::Accepted {
                verdict,
                plans_observed_distinct: false,
            } => ui::warn(&format!(
                "equivalence INCONCLUSIVE at step {step} — {}, but dispatch counts matched",
                verdict.describe()
            )),
            VerificationOutcome::Rejected(verdict) => ui::fail(&format!(
                "equivalence REJECTED at step {step} — {}. Fell back to Burn's plan.",
                verdict.describe()
            )),
            VerificationOutcome::Failed(why) => {
                ui::warn(&format!("equivalence failed at step {step} — {why}"))
            }
            VerificationOutcome::NothingToVerify => ui::kv("equivalence", "nothing to verify"),
        },
    }
    if verdicts.len() > 1 {
        ui::kv("re-verified", &format!("{} times", verdicts.len()));
    }

    ui::ok("Loop completed without the planner breaking it.");
    println!(
        "TOTAL build=blaze arch={} steps={steps} elapsed_s={:.4}",
        architecture.name(),
        elapsed.as_secs_f64()
    );
}
