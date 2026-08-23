//! blaze-bench — the benchmarking consumer of blaze-core.
//!
//! The brain lives in `blaze-core`. This crate owns the architectures under
//! test, the terminal presentation, and the three comparison branches. It is
//! deliberately thin: everything that decides anything — enumeration, the
//! confirm gate, the equivalence check, the measurement protocol, selection —
//! is in the core, so adding an architecture cannot get any of it wrong.
//!
//! ```text
//!   BLAZE_BRANCH=selection   the planner alone, against the v1 conclusions
//!   BLAZE_BRANCH=single      the planner on one architecture
//!   BLAZE_BRANCH=forced      one fixed plan, timed — the arm branch 1 drives
//!   BLAZE_BRANCH=probe       can a plan be switched inside one process?
//! ```

mod comparisons;
mod construct_bench_workloads;
mod networks;
mod render_terminal_output;
mod run_workload_through_burn;

use blaze_core::{SelectionBudget, describe_plan_outcome};
use burn::prelude::*;
use construct_bench_workloads::WorkloadConfig;
use networks::Architecture;
use render_terminal_output as ui;

fn env_usize(key: &str, default: usize) -> usize {
    std::env::var(key)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn config_from_env() -> WorkloadConfig {
    let d = WorkloadConfig::default();
    WorkloadConfig {
        batch: env_usize("BLAZE_BATCH", d.batch),
        width: env_usize("BLAZE_WIDTH", d.width),
        depth: env_usize("BLAZE_DEPTH", d.depth),
        expansion: env_usize("BLAZE_EXPANSION", d.expansion),
        seq: env_usize("BLAZE_SEQ", d.seq),
        channels: env_usize("BLAZE_CHANNELS", d.channels),
    }
}

fn budget_from_env() -> SelectionBudget {
    let d = SelectionBudget::default();
    SelectionBudget {
        // Durations, not iteration counts. A pilot run converts them into
        // counts per workload, so a 0.2 ms chain and a 120 ms MLP get
        // comparable statistical power rather than the same arbitrary number
        // of samples.
        warmup_time: std::time::Duration::from_millis(
            env_usize("BLAZE_WARMUP_MS", d.warmup_time.as_millis() as usize) as u64,
        ),
        measure_time: std::time::Duration::from_millis(
            env_usize("BLAZE_MEASURE_MS", d.measure_time.as_millis() as usize) as u64,
        ),
        min_warmup: env_usize("BLAZE_MIN_WARMUP", d.min_warmup),
        min_samples: env_usize("BLAZE_MIN_SAMPLES", d.min_samples),
        max_samples: env_usize("BLAZE_MAX_SAMPLES", d.max_samples),
        rounds: env_usize("BLAZE_ROUNDS", d.rounds),
        equivalence_rtol: std::env::var("BLAZE_RTOL")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(d.equivalence_rtol),
    }
}

fn main() {
    let branch = std::env::var("BLAZE_BRANCH").unwrap_or_else(|_| "selection".into());
    let quiet = std::env::var("BLAZE_QUIET").is_ok();

    if !quiet {
        ui::banner();
    }

    let device = Device::metal(DeviceKind::DefaultDevice);
    let config = config_from_env();
    let budget = budget_from_env();

    if !quiet {
        ui::section("Environment");
        ui::kv("branch", &branch);
        ui::kv("backend", "Metal via burn-dispatch (MslCompiler)");
        ui::kv("burn", "0.22.0-pre.2 @ 2c06be35 + blaze patch");
        ui::kv(
            "autotune level",
            &std::env::var("CUBECL_AUTOTUNE_LEVEL").unwrap_or_else(|_| "<unset — default>".into()),
        );
        ui::kv(
            "budget",
            &format!(
                "{:?} warmup · {:?} measure · {} rounds (iterations derived per workload)",
                budget.warmup_time, budget.measure_time, budget.rounds
            ),
        );
    }

    match branch.as_str() {
        "selection" => {
            comparisons::explore_adaptive_selection::reproduce_known_conclusions(&budget, &device)
        }
        "single" => {
            let name = std::env::var("BLAZE_NETWORK").unwrap_or_else(|_| "attention".into());
            let Some(architecture) = Architecture::parse(&name) else {
                ui::fail(&format!(
                    "unknown architecture {name:?} — expected one of mlp, chain, attention, cnn"
                ));
                std::process::exit(2);
            };
            let report = comparisons::explore_adaptive_selection::run_one(
                architecture,
                &config,
                &budget,
                &device,
            );
            println!();
            print!("{}", describe_plan_outcome::render(&report));
        }
        "forced" => run_forced_plan(&config, &budget, &device, quiet),
        "adaptive" => {
            let name = std::env::var("BLAZE_NETWORK").unwrap_or_else(|_| "attention".into());
            let architecture = Architecture::parse(&name).unwrap_or(Architecture::Attention);
            let steps = env_usize("BLAZE_STEPS", 400);
            comparisons::observe_adaptive_runtime::run(architecture, &config, steps, &device);
        }
        other => {
            ui::fail(&format!(
                "unknown branch {other:?} — expected selection, single, forced, or adaptive"
            ));
            std::process::exit(2);
        }
    }
}

/// Time one fixed plan, with the planner switched off entirely.
///
/// This is the arm branch 1 drives from outside: the same fixed plan is forced
/// in both the stock and patched builds, so anything that differs is patch
/// overhead rather than a planning decision. It emits a single machine-readable
/// line because the comparison happens across processes, which is the only way
/// to hold two different vendor checkouts.
fn run_forced_plan(config: &WorkloadConfig, budget: &SelectionBudget, device: &Device, quiet: bool) {
    use blaze_core::WorkloadRunner;
    use blaze_core::enumerate_partition_space::{Candidate, CandidateKind, PlanControl};

    let name = std::env::var("BLAZE_NETWORK").unwrap_or_else(|_| "attention".into());
    let architecture = Architecture::parse(&name).unwrap_or(Architecture::Attention);
    let plan = std::env::var("BLAZE_PLAN").unwrap_or_else(|_| "full".into());

    let (kind, control) = match plan.as_str() {
        "none" | "unfused" => (CandidateKind::NoFusion, PlanControl::DisableFusion),
        _ => (CandidateKind::FullFusion, PlanControl::VetoMerges(Vec::new())),
    };
    let candidate = Candidate {
        id: 0,
        kind,
        control,
    };

    let workload = construct_bench_workloads::build(architecture, config, device);
    let mut runner = run_workload_through_burn::BurnWorkloadRunner::new(device.clone(), workload);

    runner.apply(&candidate);

    // Same pilot-derived counts as the planner uses, so a forced-plan run and a
    // selection run measure the same unit. If these diverged, branch 1's
    // overhead number would be a ratio of two differently-sized measurements
    // while still looking perfectly reasonable.
    blaze_core::measure_candidate_plans::warm_up(&mut runner, budget.min_warmup);
    let pilot = {
        let start = std::time::Instant::now();
        runner.run_once();
        runner.sync();
        start.elapsed()
    };
    let (warmup_iters, sample_iters) = budget.iterations_for(pilot);
    blaze_core::measure_candidate_plans::warm_up(&mut runner, warmup_iters);

    let mut durations = Vec::new();
    for _ in 0..(sample_iters * budget.rounds) {
        let start = std::time::Instant::now();
        runner.run_once();
        runner.sync();
        durations.push(start.elapsed());
    }
    let samples = blaze_core::TimingSamples::new(plan.clone(), durations);

    if !quiet {
        ui::section("Forced plan — the planner is not involved");
        ui::kv("architecture", architecture.name());
        ui::kv("plan", kind.label());
        println!();
        ui::stat_row("median", samples.median_ms(), "ms");
        ui::stat_row("robust band (±)", samples.robust_band_pct(), "%");
    }

    println!(
        "RESULT arch={} plan={} median_ms={:.6} band_pct={:.4} n={}",
        architecture.name(),
        plan,
        samples.median_ms(),
        samples.robust_band_pct(),
        samples.len(),
    );
}
