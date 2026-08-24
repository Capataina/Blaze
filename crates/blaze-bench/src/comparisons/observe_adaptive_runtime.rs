//! Watching the adaptive runtime path do its work on a live loop.
//!
//! Everything else in this crate drives selection deliberately: it applies a
//! candidate, times it, applies the next. This branch does none of that. It
//! turns the planner on, runs an ordinary loop, and watches.
//!
//! That distinction is the whole point. The bench can afford to define the unit
//! it measures; a planner living inside somebody else's training loop cannot,
//! and the only way to know whether it copes is to give it a loop it does not
//! control and see what it decides.
//!
//! What this checks, in order of how badly each would matter:
//!
//! 1. **The loop still finishes.** Adaptive mode must never be able to break a
//!    run. A planner that improves throughput by 4% and takes down a
//!    twelve-hour job once a week is worthless.
//! 2. **The planner reaches a decision** rather than sampling forever.
//! 3. **The decision is sensible** — on a workload whose answer is already
//!    known by two independent routes, it should agree.
//! 4. **The decision is numerically honest.** A faster plan that computes
//!    something else is not a win, so the moment the planner settles on a plan
//!    of its own choosing this loop supplies a probe and makes it prove
//!    equivalence against the framework's plan. The bench's own selection path
//!    fingerprints every candidate before timing it; until this branch did the
//!    same, the live path was the one place in the project where speed alone
//!    decided something.

use crate::construct_bench_workloads::{self, WorkloadConfig};
use crate::networks::Architecture;
use crate::render_terminal_output as ui;
use blaze_core::OutputFingerprint;
use blaze_burn::drive_selection_on_live_steps::VerificationOutcome;
use burn::prelude::*;
use std::time::Instant;

/// Forward passes per step.
///
/// Must equal `blaze-baseline`'s `PASSES_PER_ITERATION` and the runner's
/// `PASSES_PER_ITERATION`. They cannot share a constant — the baseline is a
/// separate crate outside the workspace, compiled against a different Burn —
/// so this is enforced by the assertion in the head-to-head script and by
/// checking that per-step times land in the same order of magnitude.
const PASSES_PER_STEP: usize = 5;

/// Run a plain loop with the planner engaged, and report what it did.
pub fn run(architecture: Architecture, config: &WorkloadConfig, steps: usize, device: &Device) {
    ui::section("Adaptive runtime — the planner on a loop it does not control");

    let engaged = blaze_burn::engage_if_configured();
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
        ui::kv("note", "the loop below still runs, on Burn's own plan");
    }
    ui::kv("architecture", architecture.name());
    ui::kv("steps", &steps.to_string());

    let mut workload = construct_bench_workloads::build(architecture, config, device);

    // An ordinary loop. No candidate application, no timing protocol, no
    // interleaving — exactly what a user's training loop looks like from the
    // planner's point of view.
    let started = Instant::now();
    let mut milestones: Vec<(usize, String)> = Vec::new();
    let mut last_status = None;
    // Every verdict this run produced, with the step it was reached at. A list
    // rather than a single value because a drift-triggered re-selection settles
    // again and is re-verified, and each of those is its own claim.
    let mut verdicts: Vec<(usize, VerificationOutcome)> = Vec::new();

    for step in 0..steps {
        // MUST match the stock arm's passes per step. The two arms are separate
        // binaries with no shared constant, so nothing catches a divergence at
        // compile time — and a divergence here does not look like an error, it
        // looks like a spectacular result. Measured before this was fixed: the
        // stock arm ran five passes per step against this loop's one, and
        // branch 2 reported Blaze winning by 77%, which is roughly 1 − 1/5.
        for _ in 0..PASSES_PER_STEP {
            workload.forward();
        }
        device.flush();
        if device.sync().is_err() {
            ui::fail("device sync failed mid-loop — stopping");
            return;
        }

        // The equivalence gate. Polled every step rather than checked once,
        // which is what makes a re-selection after drift get re-verified for
        // free: the planner re-settles, the flag reopens, the next poll
        // catches it. It is a relaxed read behind a mutex in the settled case
        // and costs nothing worth measuring.
        //
        // The probe runs after the step's own sync, so the winner is fully in
        // force and no work is in flight. It costs two extra forward passes
        // once per settle — charged to this loop's wall clock like everything
        // else, because a correctness check the timing pretends not to have
        // paid for is not an honest number.
        if blaze_burn::drive_selection_on_live_steps::settled_choice_needs_verification() {
            let mut probe = || {
                let (values, row_len) = workload.snapshot();
                OutputFingerprint::of(&values, row_len)
            };
            let outcome = blaze_burn::drive_selection_on_live_steps::verify_settled_choice(
                &mut probe,
            );
            verdicts.push((step, outcome));
        }

        // Record status transitions rather than polling output every step, so
        // the report shows the planner's progression instead of a wall of
        // identical lines.
        let status = blaze_burn::drive_selection_on_live_steps::status();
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
    match blaze_burn::drive_selection_on_live_steps::describe_choice() {
        Some(choice) => ui::kv("decision", &choice),
        None => ui::kv("decision", "planner not installed"),
    }

    // The honesty line. Printed whatever happened, including when nothing was
    // verified — a report that silently omitted the check would read exactly
    // like one that passed it.
    println!();
    match verdicts.last() {
        None => ui::kv(
            "equivalence",
            "not exercised — the planner never settled on a plan of its own",
        ),
        Some((step, outcome)) => match outcome {
            VerificationOutcome::Accepted {
                verdict,
                plans_observed_distinct,
            } => {
                if *plans_observed_distinct {
                    ui::kv(
                        "equivalence",
                        &format!(
                            "VERIFIED at step {step} — {} against the framework's own \
                             plan, and the two plans were observed to execute differently",
                            verdict.describe()
                        ),
                    )
                } else {
                    // The agreement is real and proves less than it looks: two
                    // identical plans agree always. This project has produced
                    // three controls that ran clean while changing nothing, so
                    // this case is named rather than folded into a pass.
                    ui::warn(&format!(
                        "equivalence INCONCLUSIVE at step {step} — {}, but both probes \
                         dispatched identically, so the plans were never observed to differ",
                        verdict.describe()
                    ))
                }
            }
            VerificationOutcome::Rejected(verdict) => ui::fail(&format!(
                "equivalence REJECTED at step {step} — {}. The winner was abandoned \
                 and the framework's plan is back in force.",
                verdict.describe()
            )),
            VerificationOutcome::Failed(why) => ui::warn(&format!(
                "equivalence check did not complete at step {step} — {why}"
            )),
            VerificationOutcome::NothingToVerify => {
                ui::kv("equivalence", "nothing to verify")
            }
        },
    }
    if verdicts.len() > 1 {
        ui::kv(
            "re-verified",
            &format!(
                "{} times — each re-selection after drift is judged again",
                verdicts.len()
            ),
        );
    }

    // The loop finishing at all is the headline result here, not the timing.
    ui::ok("Loop completed without the planner breaking it.");

    // Machine-readable total, for the head-to-head against stock Burn. This is
    // wall-clock for the whole loop *including* everything selection cost —
    // discovery, sampling under suboptimal candidates, the switches themselves.
    // Reporting only the settled steady-state rate would be the flattering
    // number rather than the true one.
    println!(
        "TOTAL build=blaze arch={} steps={steps} elapsed_s={:.4}",
        architecture.name(),
        elapsed.as_secs_f64()
    );
}
