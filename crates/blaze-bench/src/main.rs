//! blaze-bench — CLI experiment runner over patched Burn (`vendor/burn-blaze`).
//!
//! Supports declarative subcommands (`train`, `select`, `single`, `forced`,
//! `adaptive`, `smoke`) as well as legacy `--train <ARCH>` and `BLAZE_BRANCH`
//! invocations used by existing reproduction scripts.

mod experiments;
mod format_bench_terminal_output;
mod run_workload_through_burn;

use blaze_core::enumerate_partition_space::{Candidate, CandidateKind, PlanControl};
use blaze_core::{SelectionBudget, TimingSamples, WorkloadRunner, describe_plan_outcome};
use blaze_workloads::burn::prelude::Device;
use blaze_workloads::forward::{Architecture, WorkloadConfig, build_forward_workload};
use blaze_workloads::training::parse_training_cli_args::{
    TrainingArguments, TrainingCliArgs, normalise_legacy_train_argv,
};
use clap::{Parser, Subcommand};
use format_bench_terminal_output as ui;
use std::time::{Duration, Instant};

#[derive(Parser)]
#[command(
    name = "blaze-bench",
    about = "Adaptive kernel fusion experiment runner against patched Burn"
)]
struct Cli {
    /// Suppress non-essential banner and environment header output.
    #[arg(long, env = "BLAZE_QUIET", global = true)]
    quiet: bool,

    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Subcommand)]
enum Command {
    /// Run a real training workload (forward + backward + optimiser step).
    Train(Box<TrainingCliArgs>),
    /// Reproduce all seven classified forward-only conclusions through blaze-core.
    Select,
    /// Run offline plan selection on a single forward-only architecture.
    Single {
        #[arg(default_value = "attention", env = "BLAZE_NETWORK")]
        network: String,
    },
    /// Time one fixed plan (`full` or `none`) with the planner switched off.
    Forced {
        #[arg(default_value = "attention", env = "BLAZE_NETWORK")]
        network: String,
        #[arg(long, default_value = "full", env = "BLAZE_PLAN")]
        plan: String,
    },
    /// Watch the live adaptive runtime planner over N forward steps.
    Adaptive {
        #[arg(default_value = "attention", env = "BLAZE_NETWORK")]
        network: String,
        #[arg(long, default_value_t = 400, env = "BLAZE_STEPS")]
        steps: usize,
    },
    /// Verify a forward-only architecture executes and produces finite values.
    Smoke {
        #[arg(default_value = "attention", env = "BLAZE_NETWORK")]
        network: String,
        #[arg(long, default_value_t = 20, env = "BLAZE_STEPS")]
        steps: usize,
    },
}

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

fn budget_from_env() -> SelectionBudget {
    let d = SelectionBudget::default();
    SelectionBudget {
        warmup_time: Duration::from_millis(env_usize(
            "BLAZE_WARMUP_MS",
            d.warmup_time.as_millis() as usize,
        ) as u64),
        measure_time: Duration::from_millis(env_usize(
            "BLAZE_MEASURE_MS",
            d.measure_time.as_millis() as usize,
        ) as u64),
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

fn known_architectures() -> String {
    Architecture::all()
        .iter()
        .map(|a| a.name())
        .collect::<Vec<_>>()
        .join(", ")
}

fn parse_architecture_or_exit(name: &str) -> Architecture {
    match Architecture::parse(name) {
        Some(arch) => arch,
        None => {
            ui::fail(&format!(
                "unknown architecture {name:?} — expected one of {}",
                known_architectures()
            ));
            std::process::exit(2);
        }
    }
}

fn resolve_command(cli: Cli) -> (bool, Command) {
    let quiet = cli.quiet || std::env::var("BLAZE_QUIET").is_ok();
    if let Some(cmd) = cli.command {
        return (quiet, cmd);
    }
    let branch = std::env::var("BLAZE_BRANCH").unwrap_or_else(|_| "selection".into());
    let network = std::env::var("BLAZE_NETWORK").unwrap_or_else(|_| "attention".into());
    let cmd = match branch.as_str() {
        "selection" | "select" => Command::Select,
        "single" => Command::Single { network },
        "forced" => Command::Forced {
            network,
            plan: std::env::var("BLAZE_PLAN").unwrap_or_else(|_| "full".into()),
        },
        "adaptive" => Command::Adaptive {
            network,
            steps: env_usize("BLAZE_STEPS", 400),
        },
        "smoke" => Command::Smoke {
            network,
            steps: env_usize("BLAZE_STEPS", 20),
        },
        other => {
            ui::fail(&format!(
                "unknown branch {other:?} — expected selection, single, forced, adaptive or smoke"
            ));
            std::process::exit(2);
        }
    };
    (quiet, cmd)
}

fn main() {
    let argv = normalise_legacy_train_argv(std::env::args().collect());
    let cli = Cli::parse_from(argv);
    let (quiet, command) = resolve_command(cli);

    if let Command::Train(train_args) = command {
        match train_args.into_validated() {
            Ok(validated) => run_real_training(&validated),
            Err(problem) => {
                ui::fail(&problem);
                std::process::exit(2);
            }
        }
        return;
    }

    if !quiet {
        ui::banner();
    }

    let device = blaze_workloads::default_device();
    let config = config_from_env();
    let budget = budget_from_env();

    if !quiet {
        ui::section("Environment");
        ui::kv("burn", "0.22.0-pre.2 @ 2c06be35 + blaze patch");
        ui::kv(
            "autotune level",
            &std::env::var("CUBECL_AUTOTUNE_LEVEL").unwrap_or_else(|_| "<unset — default>".into()),
        );
        ui::kv(
            "budget",
            &format!(
                "{:?} warmup · {:?} measure · {} rounds",
                budget.warmup_time, budget.measure_time, budget.rounds
            ),
        );
    }

    match command {
        Command::Select => {
            experiments::run_offline_plan_selection::reproduce_known_conclusions(&budget, &device);
        }
        Command::Single { network } => {
            let arch = parse_architecture_or_exit(&network);
            let report =
                experiments::run_offline_plan_selection::run_one(arch, &config, &budget, &device);
            println!();
            print!("{}", describe_plan_outcome::render(&report));
        }
        Command::Forced { network, plan } => {
            let arch = parse_architecture_or_exit(&network);
            run_forced_plan(arch, &plan, &config, &budget, &device, quiet);
        }
        Command::Adaptive { network, steps } => {
            let arch = parse_architecture_or_exit(&network);
            experiments::observe_live_adaptive_runtime::run(arch, &config, steps, &device);
        }
        Command::Smoke { network, steps } => {
            let arch = parse_architecture_or_exit(&network);
            run_smoke_check(arch, steps, &config, &device);
        }
        Command::Train(_) => unreachable!(),
    }
}

fn run_real_training(arguments: &TrainingArguments) {
    ui::banner();
    ui::section("Real training workload — a backward pass, on data");
    ui::kv("architecture", arguments.architecture.name());
    ui::kv("dataset", arguments.architecture.dataset());
    ui::kv("build", "patched — vendor/burn-blaze");

    if let Some(boundaries) = arguments.veto_boundaries.as_ref() {
        burn_fusion::blaze_plan_control::set_veto_boundaries(Some(boundaries.clone()));
    }

    if blaze_burn::adaptive_requested() {
        let in_force = burn_fusion::blaze_plan_control::veto_mask();
        let has_boundaries = burn_fusion::blaze_plan_control::has_veto_boundaries();
        if in_force != 0 || has_boundaries {
            ui::fail(&format!(
                "a forced plan is in force (veto mask {in_force:#x}, boundaries {}) and \
                 burn.toml requests the adaptive planner. Clear BLAZE_VETO_MASK / \
                 BLAZE_VETO_BOUNDARIES and drop --veto-mask / --veto-boundaries, or disable \
                 `planner = \"adaptive\"` in burn.toml.",
                burn_fusion::blaze_plan_control::veto_boundaries_label()
            ));
            std::process::exit(2);
        }
    }

    let device = blaze_workloads::default_device();
    let wants_structure = arguments.smoke
        || arguments.veto_mask.is_some()
        || arguments.veto_boundaries.is_some()
        || std::env::var("BLAZE_MAX_OPS_PER_KERNEL").is_ok();
    let mut observer = experiments::observe_adaptive_training::AdaptivePlannerObserver::engage(
        arguments.veto_mask,
        wants_structure,
    );
    if observer.is_engaged() {
        let binding = blaze_burn::RuntimeContractBinding {
            workload_key: format!("train:{}", arguments.architecture.name()),
            shape: blaze_core::guard::WorkloadShape {
                dims: vec![
                    blaze_workloads::training::adapters::batch_size(arguments.architecture),
                    arguments.hidden_width.unwrap_or(0),
                    arguments.model_dim.unwrap_or(0),
                    arguments.experts.unwrap_or(0),
                ],
                dtype: "f32".into(),
            },
            device: blaze_core::guard::DeviceIdentity {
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
                "veto boundaries {}",
                boundaries
                    .iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join(" ")
            ),
        );
    }
    if let Some(mask) = arguments.veto_mask {
        ui::kv("forced plan", &format!("veto mask {mask:#x}"));
        ui::warn(
            "a veto mask reaches stream positions 0–63 only; use --veto-boundaries for full reach.",
        );
    }
    if let Ok(cap) = std::env::var("BLAZE_MAX_OPS_PER_KERNEL") {
        ui::kv("ops-per-kernel cap", &cap);
    }

    match blaze_workloads::training::run_training_job(arguments, &device, &mut observer) {
        Ok(_) => ui::ok("Training run completed without the planner breaking it."),
        Err(problem) => {
            ui::fail(&problem);
            std::process::exit(1);
        }
    }
}

fn run_forced_plan(
    architecture: Architecture,
    plan: &str,
    config: &WorkloadConfig,
    budget: &SelectionBudget,
    device: &Device,
    quiet: bool,
) {
    let (kind, control) = match plan {
        "none" | "unfused" => (CandidateKind::NoFusion, PlanControl::DisableFusion),
        _ => (
            CandidateKind::FullFusion,
            PlanControl::VetoMerges(Vec::new()),
        ),
    };
    let candidate = Candidate {
        id: 0,
        kind,
        control,
    };

    let workload = build_forward_workload(architecture, config, device);
    let mut runner = run_workload_through_burn::BurnWorkloadRunner::new(device.clone(), workload);

    runner.apply(&candidate);

    blaze_core::measure_candidate_plans::warm_up(&mut runner, budget.min_warmup);
    let pilot = {
        let start = Instant::now();
        runner.run_once();
        runner.sync();
        start.elapsed()
    };
    let (warmup_iters, sample_iters) = budget.iterations_for(pilot);
    blaze_core::measure_candidate_plans::warm_up(&mut runner, warmup_iters);

    let mut durations = Vec::new();
    for _ in 0..(sample_iters * budget.rounds) {
        let start = Instant::now();
        runner.run_once();
        runner.sync();
        durations.push(start.elapsed());
    }
    let samples = TimingSamples::new(plan.to_string(), durations);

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

fn run_smoke_check(
    architecture: Architecture,
    passes: usize,
    config: &WorkloadConfig,
    device: &Device,
) {
    let mut workload = build_forward_workload(architecture, config, device);

    ui::section("Smoke check — does it run, and are the outputs numbers?");
    ui::kv("architecture", architecture.name());
    ui::kv("topology", architecture.topology());
    ui::kv("shape", &workload.describe());

    let started = Instant::now();
    for _ in 0..passes {
        workload.forward();
    }
    device.flush();
    device
        .sync()
        .expect("device sync failed — the smoke check proves nothing without it");
    let elapsed = started.elapsed();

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
    ui::kv(
        "output values",
        &format!("{} (row length {row})", values.len()),
    );

    if let Some((index, value)) = first_bad {
        ui::fail(&format!(
            "output is not finite — first offender at index {index} is {value}"
        ));
        std::process::exit(1);
    }

    ui::kv("range", &format!("{min:.6} … {max:.6}"));
    ui::kv("mean", &format!("{:.9}", sum / values.len() as f64));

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
