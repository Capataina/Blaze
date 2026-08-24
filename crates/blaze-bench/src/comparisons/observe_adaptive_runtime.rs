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

use crate::construct_bench_workloads::{self, WorkloadConfig};
use crate::networks::Architecture;
use crate::render_terminal_output as ui;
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
