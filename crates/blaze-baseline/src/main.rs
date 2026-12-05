//! blaze-baseline — stock Burn control arm compiled against pristine `vendor/burn-stock`.
//!
//! Uses the shared `blaze-workloads` crate via Cargo `[patch]` so every forward
//! graph, dataset, and training loop is identical to `blaze-bench` by construction.

use blaze_workloads::forward::{Architecture, WorkloadConfig, build_forward_workload};
use blaze_workloads::training::parse_training_cli_args::{
    TrainingArguments, TrainingCliArgs, normalise_legacy_train_argv,
};
use blaze_workloads::training::run_two_phase_training_loop::StockArmObserver;
use clap::{Parser, Subcommand};
use std::time::{Duration, Instant};

/// Matches `blaze-bench`'s `PASSES_PER_ITERATION`.
const PASSES_PER_ITERATION: usize = 5;

#[derive(Parser)]
#[command(
    name = "blaze-baseline",
    about = "Stock Burn control arm against pristine vendor/burn-stock"
)]
struct Cli {
    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Subcommand)]
enum Command {
    /// Run a real training workload against pristine Burn.
    Train(Box<TrainingCliArgs>),
    /// Run a forward-only timing or total-steps benchmark against pristine Burn.
    Forward {
        #[arg(default_value = "attention", env = "BLAZE_NETWORK")]
        network: String,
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

fn run_real_training(arguments: &TrainingArguments) {
    if arguments.veto_mask.is_some() || arguments.veto_boundaries.is_some() {
        eprintln!(
            "--veto-mask and --veto-boundaries require patched Burn; \
             run them against `blaze-bench` instead."
        );
        std::process::exit(2);
    }

    println!("blaze-baseline — real training workload, against PRISTINE Burn");
    println!("  architecture  {}", arguments.architecture.name());
    println!("  dataset       {}", arguments.architecture.dataset());
    println!("  build         stock — vendor/burn-stock");

    let device = blaze_workloads::default_device();
    let mut observer = StockArmObserver;

    if let Err(problem) =
        blaze_workloads::training::run_training_job(arguments, &device, &mut observer)
    {
        eprintln!("training run failed: {problem}");
        std::process::exit(1);
    }
}

fn run_forward_benchmark(network: &str) {
    let Some(architecture) = Architecture::parse(network) else {
        eprintln!("unknown architecture {network:?}");
        std::process::exit(2);
    };

    let device = blaze_workloads::default_device();
    let config = config_from_env();
    let mut workload = build_forward_workload(architecture, &config, &device);

    let mut run_once = || {
        for _ in 0..PASSES_PER_ITERATION {
            workload.forward();
        }
        device.flush();
        device.sync().expect("device sync failed");
    };

    if let Ok(total_steps) = std::env::var("BLAZE_TOTAL_STEPS")
        .unwrap_or_default()
        .parse::<usize>()
    {
        let started = Instant::now();
        for _ in 0..total_steps {
            run_once();
        }
        let elapsed = started.elapsed();
        println!(
            "TOTAL build=stock arch={} steps={total_steps} elapsed_s={:.4}",
            architecture.name(),
            elapsed.as_secs_f64()
        );
        return;
    }

    let warmup_ms = env_usize("BLAZE_WARMUP_MS", 500) as u64;
    let measure_ms = env_usize("BLAZE_MEASURE_MS", 1000) as u64;
    let min_warmup = env_usize("BLAZE_MIN_WARMUP", 3);
    let min_samples = env_usize("BLAZE_MIN_SAMPLES", 15);
    let max_samples = env_usize("BLAZE_MAX_SAMPLES", 200);
    let rounds = env_usize("BLAZE_ROUNDS", 3);

    for _ in 0..min_warmup {
        run_once();
    }
    let pilot = {
        let start = Instant::now();
        run_once();
        start.elapsed()
    };
    let pilot_ns = pilot.as_nanos().max(1);
    let warmup_iters = ((Duration::from_millis(warmup_ms).as_nanos() / pilot_ns) as usize)
        .clamp(min_warmup, max_samples);
    let sample_iters = ((Duration::from_millis(measure_ms).as_nanos() / pilot_ns) as usize)
        .clamp(min_samples, max_samples);

    for _ in 0..warmup_iters {
        run_once();
    }
    let mut samples_ms = Vec::with_capacity(sample_iters * rounds);
    for _ in 0..(sample_iters * rounds) {
        let start = Instant::now();
        run_once();
        samples_ms.push(start.elapsed().as_secs_f64() * 1e3);
    }
    samples_ms.sort_by(f64::total_cmp);
    let n = samples_ms.len();
    let median = if n.is_multiple_of(2) {
        (samples_ms[n / 2 - 1] + samples_ms[n / 2]) / 2.0
    } else {
        samples_ms[n / 2]
    };
    let p5 = samples_ms[((0.05 * (n - 1) as f64).round() as usize).min(n - 1)];
    let p95 = samples_ms[((0.95 * (n - 1) as f64).round() as usize).min(n - 1)];
    let band_pct = if median > 0.0 {
        (p95 - p5) / (2.0 * median) * 100.0
    } else {
        0.0
    };

    println!(
        "RESULT arch={} plan=stock median_ms={median:.6} band_pct={band_pct:.4} n={n}",
        architecture.name()
    );
}

fn main() {
    let argv = normalise_legacy_train_argv(std::env::args().collect());
    let cli = Cli::parse_from(argv);
    match cli.command {
        Some(Command::Train(train_args)) => match train_args.into_validated() {
            Ok(validated) => run_real_training(&validated),
            Err(problem) => {
                eprintln!("{problem}");
                std::process::exit(2);
            }
        },
        Some(Command::Forward { network }) => run_forward_benchmark(&network),
        None => {
            let network = std::env::var("BLAZE_NETWORK").unwrap_or_else(|_| "attention".into());
            run_forward_benchmark(&network);
        }
    }
}
