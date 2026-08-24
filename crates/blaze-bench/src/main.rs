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
//!   BLAZE_BRANCH=adaptive    the live runtime planner over N training steps
//!   BLAZE_BRANCH=smoke       does this architecture run and produce finite
//!                            numbers? No timing, no planning, seconds not
//!                            minutes — the gate a newly-added network passes
//!                            before it is allowed near a measurement
//! ```

mod comparisons;
mod construct_bench_workloads;
mod networks;
mod render_terminal_output;
mod run_workload_through_burn;
mod training;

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
        se_reduction: env_usize("BLAZE_SE_REDUCTION", d.se_reduction),
        groups: env_usize("BLAZE_GROUPS", d.groups),
        embed: env_usize("BLAZE_EMBED", d.embed),
        experts: env_usize("BLAZE_EXPERTS", d.experts),
        heads: env_usize("BLAZE_HEADS", d.heads),
    }
}

/// The accepted architecture names, derived from the enum rather than retyped.
///
/// The list used to be a literal in two error messages, which is a drift source
/// with no failure mode: adding an architecture leaves both strings quietly
/// wrong, and the only reader who notices is someone already confused about why
/// their name was rejected. Aliases are not listed — `Architecture::parse` still
/// accepts them, this is the canonical set.
fn known_architectures() -> String {
    Architecture::all()
        .iter()
        .map(|a| a.name())
        .collect::<Vec<_>>()
        .join(", ")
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
    // The training mode is reached by flag rather than by BLAZE_BRANCH, because
    // the same flags have to drive `blaze-baseline` too and that binary shares
    // this code by source rather than by dependency. No `--train`, no training
    // mode: every existing environment-driven branch below is untouched.
    match training::parse_training_arguments::parse(std::env::args().skip(1)) {
        Err(problem) => {
            ui::fail(&problem);
            std::process::exit(2);
        }
        Ok(Some(arguments)) => {
            run_real_training(&arguments);
            return;
        }
        Ok(None) => {}
    }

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
                    "unknown architecture {name:?} — expected one of {}",
                    known_architectures()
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
        "smoke" => run_smoke_check(&config, &device),
        "adaptive" => {
            let name = std::env::var("BLAZE_NETWORK").unwrap_or_else(|_| "attention".into());
            let architecture = Architecture::parse(&name).unwrap_or(Architecture::Attention);
            let steps = env_usize("BLAZE_STEPS", 400);
            comparisons::observe_adaptive_runtime::run(architecture, &config, steps, &device);
        }
        other => {
            ui::fail(&format!(
                "unknown branch {other:?} — expected selection, single, forced, adaptive or smoke"
            ));
            std::process::exit(2);
        }
    }
}

/// Branch 4 — a real training run, with the adaptive planner watching.
///
/// The patched arm. `blaze-baseline` has the mirror of this function against
/// pristine Burn, and the only difference between the two is the observer: this
/// one engages the planner and drives its equivalence gate, that one does
/// nothing. Everything else — the models, the data order, the loop, the trace
/// — is the same source compiled twice.
fn run_real_training(arguments: &training::parse_training_arguments::TrainingArguments) {
    ui::banner();
    ui::section("Real training workload — a backward pass, on data");
    ui::kv("architecture", arguments.architecture.name());
    ui::kv("dataset", arguments.architecture.dataset());
    ui::kv("build", "patched — vendor/burn-blaze");

    // The boundary list reaches the patch through the environment, because the
    // patch parses it there and exposes no setter. It must be set before ANY
    // control is touched: `ensure_loaded` reads every variable once behind a
    // flag, so a variable set after the first fusion decision is never seen.
    //
    // SAFETY: this runs at the top of `run_real_training`, before the device is
    // constructed and therefore before Burn starts any thread. `set_var` is
    // unsafe in edition 2024 because it races with concurrent readers; there
    // are none yet.
    if let Some(boundaries) = arguments.veto_boundaries.as_ref() {
        let joined = boundaries
            .iter()
            .map(|b| b.to_string())
            .collect::<Vec<_>>()
            .join(",");
        unsafe { std::env::set_var("BLAZE_VETO_BOUNDARIES", &joined) };
    }

    // A forced plan and an adaptive planner are two writers to one global mask,
    // and the planner wins every race.
    //
    // The guard tests what is IN FORCE rather than what was passed on the
    // command line, and that distinction was found by attacking it: the patch
    // reads `BLAZE_VETO_MASK` and `BLAZE_VETO_BOUNDARIES` from the environment
    // itself, so a run with no flag at all could still be masked. Checking only
    // the CLI argument let `BLAZE_VETO_MASK=0x3f` through with the planner
    // engaged — and that mask governs step-1 exploration, which is the window
    // the planner's entire candidate space is built from, so its "Burn's own
    // pick" reference arm would have been silently measured under a forced
    // partition.
    if blaze_burn::adaptive_requested() {
        let in_force = burn_fusion::blaze_plan_control::veto_mask();
        let boundaries = std::env::var("BLAZE_VETO_BOUNDARIES").unwrap_or_default();
        if in_force != 0 || !boundaries.trim().is_empty() {
            ui::fail(&format!(
                "a forced plan is in force (veto mask {in_force:#x}, boundaries {:?}) and \
                 burn.toml requests the adaptive planner. The planner would overwrite the \
                 mask, and the forced plan governs the step-1 exploration its candidate \
                 space is built from. Unset BLAZE_VETO_MASK / BLAZE_VETO_BOUNDARIES and \
                 drop --veto-mask / --veto-boundaries, or use a burn.toml without \
                 `planner = \"adaptive\"`.",
                if boundaries.trim().is_empty() { "none" } else { boundaries.trim() }
            ));
            std::process::exit(2);
        }
    }

    let device = Device::metal(DeviceKind::DefaultDevice);
    // The structural counts are armed for a smoke run or a forced-plan run —
    // never for an ordinary timing run, which would carry an instrument the
    // pristine baseline arm does not have.
    let wants_structure = arguments.smoke
        || arguments.veto_mask.is_some()
        || arguments.veto_boundaries.is_some()
        || std::env::var("BLAZE_MAX_OPS_PER_KERNEL").is_ok();
    let mut observer = comparisons::train_real_workload::AdaptivePlannerObserver::engage(
        arguments.veto_mask,
        wants_structure,
    );
    ui::kv(
        "planner",
        if observer.is_engaged() {
            "adaptive — engaged"
        } else {
            "static — burn.toml does not request adaptive"
        },
    );
    if let Some(boundaries) = arguments.veto_boundaries.as_ref() {
        ui::kv(
            "forced plan",
            &format!(
                "veto boundaries {} — no position ceiling",
                boundaries
                    .iter()
                    .map(|b| b.to_string())
                    .collect::<Vec<_>>()
                    .join(" ")
            ),
        );
    }
    if let Some(mask) = arguments.veto_mask {
        ui::kv("forced plan", &format!("veto mask {mask:#x}"));
        // The ceiling, stated wherever the flag's reach is claimed. A mask
        // sweep that finds nothing is indistinguishable from a winning cut
        // sitting above 63, and on attention under a backward pass that is
        // about half the discovered boundaries.
        ui::warn(
            "a veto MASK reaches stream positions 0-63 only — the patch tests \
             `boundary < 64` before consulting it. Training graphs discover \
             boundaries well past that (attention reaches 197), so use \
             --veto-boundaries for anything that must address the whole graph.",
        );
        // The caveat travels with the flag rather than living only in a
        // document, because this is exactly the number someone will quote.
        ui::kv(
            "caveat",
            "cut positions are STREAM positions and do not map 1:1 onto the \
             forward-only ones — under a backward pass the same graph discovers \
             an order of magnitude more of them, so a mask is an exploration \
             tool, never a replay of a forward-only winner",
        );
    }
    if let Ok(cap) = std::env::var("BLAZE_MAX_OPS_PER_KERNEL") {
        ui::kv("ops-per-kernel cap", &cap);
    }

    match training::run_training_job(arguments, &device, &mut observer) {
        Ok(_) => ui::ok("Training run completed without the planner breaking it."),
        Err(problem) => {
            ui::fail(&problem);
            std::process::exit(1);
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

/// Does this architecture run, and are its outputs numbers?
///
/// The gate a newly-added network passes before it is allowed anywhere near a
/// measurement, and it exists because **timing a workload does not check it.**
/// A forward pass that returns nothing but NaN produces a perfectly respectable
/// median and a tight noise band; every timing branch in this crate would
/// report it as a healthy result. The distinction matters most exactly when a
/// network is new, which is when nobody has any prior reason to trust it.
///
/// So this reads the output back to the host and inspects it. No planner, no
/// candidate enumeration, no interleaving — this is not a measurement and its
/// numbers must never be quoted as one. It is seconds, and it either passes or
/// names the first value that failed.
///
/// Exits non-zero on failure so a driver script can gate on it.
fn run_smoke_check(config: &WorkloadConfig, device: &Device) {
    let name = std::env::var("BLAZE_NETWORK").unwrap_or_else(|_| "attention".into());
    let Some(architecture) = Architecture::parse(&name) else {
        ui::fail(&format!(
            "unknown architecture {name:?} — expected one of {}",
            known_architectures()
        ));
        std::process::exit(2);
    };
    let passes = env_usize("BLAZE_STEPS", 20);

    let mut workload = construct_bench_workloads::build(architecture, config, device);

    ui::section("Smoke check — does it run, and are the outputs numbers?");
    ui::kv("architecture", architecture.name());
    ui::kv("topology", architecture.topology());
    ui::kv("shape", &workload.describe());

    // Run the graph repeatedly first. A network can succeed once and fail on
    // reuse — a cached plan, a stale buffer, an operation whose second call
    // takes a different path — and a single pass would not see it.
    let started = std::time::Instant::now();
    for _ in 0..passes {
        workload.forward();
    }
    device.flush();
    device
        .sync()
        .expect("device sync failed — the smoke check proves nothing without it");
    let elapsed = started.elapsed();

    // Then read one output back and actually look at it.
    let (values, row) = workload.snapshot();

    if values.is_empty() {
        ui::fail("the workload produced no output at all");
        std::process::exit(1);
    }

    let mut first_bad: Option<(usize, f32)> = None;
    let mut min = f32::INFINITY;
    let mut max = f32::NEG_INFINITY;
    let mut sum = 0.0f64;
    for (i, v) in values.iter().enumerate() {
        if !v.is_finite() {
            if first_bad.is_none() {
                first_bad = Some((i, *v));
            }
            continue;
        }
        min = min.min(*v);
        max = max.max(*v);
        sum += *v as f64;
    }

    println!();
    ui::kv("passes", &format!("{passes} in {elapsed:?}"));
    ui::kv("output values", &format!("{} (row length {row})", values.len()));

    if let Some((index, value)) = first_bad {
        ui::fail(&format!(
            "output is not finite — first offender at index {index} is {value}"
        ));
        std::process::exit(1);
    }

    ui::kv("range", &format!("{min:.6} … {max:.6}"));
    ui::kv("mean", &format!("{:.9}", sum / values.len() as f64));

    // A graph that has collapsed to a constant is technically finite and
    // completely useless as a fusion workload — every plan would agree on it
    // trivially. Worth naming, but not worth failing on: a legitimate
    // architecture could produce it at some degenerate shape.
    if (max - min).abs() < f32::EPSILON {
        ui::kv(
            "warning",
            "every output value is identical — check the shape before measuring",
        );
    }

    println!(
        "SMOKE arch={} passes={passes} values={} finite=true min={min:.6} max={max:.6}",
        architecture.name(),
        values.len(),
    );
}
