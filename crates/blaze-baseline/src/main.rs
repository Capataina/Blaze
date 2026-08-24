//! The stock arm — the same workload, against pristine Burn.
//!
//! # Why this is a separate binary rather than a flag
//!
//! Two crates named `burn` at different paths cannot coexist in one dependency
//! graph; their types do not unify. So comparing patched against pristine means
//! two binaries, and the comparison happens across processes.
//!
//! # Why the network source is included by path
//!
//! ```ignore
//! #[path = "../../blaze-bench/src/networks/mod.rs"]
//! mod networks;
//! ```
//!
//! The workload definitions are shared **by source**, not by crate. A crate
//! dependency is impossible here, and re-typing the models would be worse than
//! impossible — it would be quietly wrong, because the two arms would drift and
//! the overhead measurement would silently become a comparison of two different
//! graphs.
//!
//! This way the operation graph is identical by construction. The only
//! difference between the two binaries is which Burn they were compiled
//! against, which is exactly the variable being measured.
//!
//! # What this binary must never gain
//!
//! Any dependency on `blaze_plan_control`, `blaze-core`, or anything else
//! Blaze-side. It has none, and it cannot: stock Burn does not carry the patch.
//! That absence is the point — it is what makes this a baseline rather than a
//! second treatment.

// `allow(dead_code)` on both shared trees, and only here.
//
// These files are one source compiled into two binaries, and each binary uses a
// different part of them: blaze-bench constructs the adaptive observer and never
// the stock one, this crate does the reverse, and neither uses every network
// helper. Silencing it at the module declaration keeps the warning live where it
// can catch something — inside blaze-bench, whose own build sees the same source
// with dead-code detection fully on.
#[allow(dead_code)]
#[path = "../../blaze-bench/src/networks/mod.rs"]
mod networks;

// The real training workloads, shared the same way and for the same reason.
// This tree is written to be includable here: nothing under it names
// `blaze-core`, `blaze-burn` or `burn_fusion`, because pristine Burn has none
// of them. The planner-specific half lives on the other side of a trait, and
// this binary passes the observer that does nothing.
#[allow(dead_code)]
#[path = "../../blaze-bench/src/training/mod.rs"]
mod training;

use burn::prelude::*;
use burn::tensor::Distribution;
use networks::Architecture;
use std::time::Instant;

/// Matches `blaze-bench`'s `PASSES_PER_ITERATION`. If these ever diverge the
/// two arms stop measuring the same unit, and the overhead number becomes a
/// ratio of two different things while still looking plausible.
const PASSES_PER_ITERATION: usize = 5;

fn env_usize(key: &str, default: usize) -> usize {
    std::env::var(key)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

/// A real training run against pristine Burn.
///
/// The stock arm of branch 4. Which fusion setting stock Burn is on — full or
/// none — is decided by `burn.toml` and set by the driver script, exactly as
/// branch 2 does it; this binary cannot know and does not try to guess, so the
/// arm label comes in as an argument and is recorded in the trace verbatim.
fn run_real_training(arguments: &training::parse_training_arguments::TrainingArguments) {
    // Refused, not ignored. Pristine Burn has no plan control at all — that
    // absence is what makes this crate a baseline rather than a second
    // treatment — so a forced mask here cannot do anything. Ignoring it would
    // produce a run whose trace named a plan that never existed, which is worse
    // than a run that did not happen.
    if arguments.veto_mask.is_some() || arguments.veto_boundaries.is_some() {
        eprintln!(
            "--veto-mask and --veto-boundaries force a fusion plan through the Blaze patch, \
             and this binary is compiled against PRISTINE Burn, which has no such control. \
             Run it against target/release/blaze-bench instead."
        );
        std::process::exit(2);
    }

    println!("blaze-baseline — real training workload, against PRISTINE Burn");
    println!("  architecture  {}", arguments.architecture.name());
    println!("  dataset       {}", arguments.architecture.dataset());
    println!("  build         stock — vendor/burn-stock");

    let device = Device::metal(DeviceKind::DefaultDevice);
    let mut observer = training::run_hand_rolled_training_loop::StockArmObserver;

    match training::run_training_job(arguments, &device, &mut observer) {
        Ok(_) => {}
        Err(problem) => {
            eprintln!("training run failed: {problem}");
            std::process::exit(1);
        }
    }
}

fn main() {
    // Must mirror blaze-bench's dispatch exactly, including happening before
    // anything else: a stock arm that ignored `--train` would fall through to
    // the forward-only branches and emit a RESULT line where the driver script
    // expected a TRAIN line, which reads as a missing run rather than as a
    // wrong one.
    match training::parse_training_arguments::parse(std::env::args().skip(1)) {
        Err(problem) => {
            eprintln!("{problem}");
            std::process::exit(2);
        }
        Ok(Some(arguments)) => {
            run_real_training(&arguments);
            return;
        }
        Ok(None) => {}
    }

    let device = Device::metal(DeviceKind::DefaultDevice);
    // Same seed as blaze-bench, so the weights are identical and the only
    // difference between the arms is the framework build.
    device.seed(0xB1A2E_5EED);

    let name = std::env::var("BLAZE_NETWORK").unwrap_or_else(|_| "attention".into());
    let architecture = Architecture::parse(&name).unwrap_or(Architecture::Attention);

    let batch = env_usize("BLAZE_BATCH", 256);
    let width = env_usize("BLAZE_WIDTH", 1024);
    let depth = env_usize("BLAZE_DEPTH", 8);
    let expansion = env_usize("BLAZE_EXPANSION", 4);
    let seq = env_usize("BLAZE_SEQ", 256);
    let channels = env_usize("BLAZE_CHANNELS", 32);
    let warmup = env_usize("BLAZE_WARMUP", 12);
    let samples = env_usize("BLAZE_SAMPLES", 15);
    let rounds = env_usize("BLAZE_ROUNDS", 3);

    let mut forward: Box<dyn FnMut()> = match architecture {
        Architecture::ResidualStack => {
            let shape = networks::ResidualStackShape {
                width,
                depth,
                expansion,
                ..Default::default()
            };
            let model = shape.init(&device);
            let input = Tensor::<2>::random(
                [batch, shape.input_features],
                Distribution::Default,
                &device,
            );
            let mut sink = None;
            Box::new(move || {
                for _ in 0..PASSES_PER_ITERATION {
                    sink = Some(model.forward(input.clone()));
                }
            })
        }
        Architecture::ElementwiseChain => {
            let shape = networks::ElementwiseChainShape {
                batch,
                width,
                depth,
            };
            let chain = shape.init(&device);
            let input =
                Tensor::<2>::random([batch, width], Distribution::Default, &device);
            let mut sink = None;
            Box::new(move || {
                for _ in 0..PASSES_PER_ITERATION {
                    sink = Some(chain.forward(input.clone()));
                }
            })
        }
        Architecture::Attention => {
            let shape = networks::AttentionBlockShape {
                batch: batch.min(64),
                seq,
                dim: width,
                depth,
            };
            let stack = shape.init(&device);
            let input = Tensor::<3>::random(
                [shape.batch, shape.seq, shape.dim],
                Distribution::Default,
                &device,
            );
            let mut sink = None;
            Box::new(move || {
                for _ in 0..PASSES_PER_ITERATION {
                    sink = Some(stack.forward(input.clone()));
                }
            })
        }
        Architecture::SqueezeExcitation => {
            // Clamps must match blaze-bench's adapter exactly. If they drift
            // the two arms silently measure different networks, which does not
            // present as an error — it presents as a patch overhead figure.
            let shape = networks::SqueezeExcitationShape {
                batch: batch.min(32),
                size: width.min(64),
                channels,
                expansion,
                reduction: env_usize("BLAZE_SE_REDUCTION", 4),
                depth: depth.min(6),
            };
            let stack = shape.init(&device);
            let input = Tensor::<4>::random(
                [shape.batch, shape.channels, shape.size, shape.size],
                Distribution::Default,
                &device,
            );
            let mut sink = None;
            Box::new(move || {
                for _ in 0..PASSES_PER_ITERATION {
                    sink = Some(stack.forward(input.clone()));
                }
            })
        }
        Architecture::GroupNormTower => {
            let shape = networks::GroupNormTowerShape {
                batch: batch.min(32),
                size: width.min(64),
                channels,
                groups: env_usize("BLAZE_GROUPS", 8),
                depth: depth.min(6),
                ..Default::default()
            };
            let tower = shape.init(&device);
            let input = Tensor::<4>::random(
                [shape.batch, shape.channels, shape.size, shape.size],
                Distribution::Default,
                &device,
            );
            let mut sink = None;
            Box::new(move || {
                for _ in 0..PASSES_PER_ITERATION {
                    sink = Some(tower.forward(input.clone()));
                }
            })
        }
        Architecture::Convolutional => {
            let shape = networks::ConvolutionalNetworkShape {
                batch: batch.min(128),
                size: width.min(256),
                channels,
                depth: depth.min(4),
            };
            let net = shape.init(&device);
            let input = Tensor::<4>::random(
                [shape.batch, 1, shape.size, shape.size],
                Distribution::Default,
                &device,
            );
            let mut sink = None;
            Box::new(move || {
                for _ in 0..PASSES_PER_ITERATION {
                    sink = Some(net.forward(input.clone()));
                }
            })
        }
        Architecture::GemmEpilogue => {
            // No clamp: 2-D and matmul-dominated, same as ResidualStack and
            // ElementwiseChain above. Must match blaze-bench's adapter exactly
            // — see that crate's construct_bench_workloads.rs.
            let shape = networks::GemmEpilogueShape {
                batch,
                width,
                depth,
            };
            let stack = shape.init(&device);
            let input =
                Tensor::<2>::random([shape.batch, shape.width], Distribution::Default, &device);
            let mut sink = None;
            Box::new(move || {
                for _ in 0..PASSES_PER_ITERATION {
                    sink = Some(stack.forward(input.clone()));
                }
            })
        }
        Architecture::DepthwiseSeparable => {
            // Clamps must match blaze-bench's adapter exactly. If they drift
            // the two arms silently measure different networks, which does
            // not present as an error — it presents as a patch overhead
            // figure.
            let shape = networks::DepthwiseSeparableShape {
                batch: batch.min(32),
                size: width.min(64),
                channels,
                depth: depth.min(6),
            };
            let stack = shape.init(&device);
            let input = Tensor::<4>::random(
                [shape.batch, shape.channels, shape.size, shape.size],
                Distribution::Default,
                &device,
            );
            let mut sink = None;
            Box::new(move || {
                for _ in 0..PASSES_PER_ITERATION {
                    sink = Some(stack.forward(input.clone()));
                }
            })
        }

        // ---------------------------------------------- batch 1, 2026-08-24
        //
        // Five families added for the evidence-matrix campaign. Every clamp
        // below is copied from blaze-bench's adapter rather than re-derived,
        // for the reason the arms above already state: a clamp that drifts
        // between the arms does not present as an error, it presents as a
        // patch-overhead figure. Four of the five take the config straight
        // through with no clamp at all; only `qk` clamps batch, matching the
        // attention arm, because it carries the same [batch, seq, seq] score
        // matrix.
        Architecture::LayerNormSeam => {
            let shape = networks::LayerNormSeamShape {
                batch,
                width,
                depth,
                ..Default::default()
            };
            let stack = shape.init(&device);
            let input = Tensor::<2>::random([batch, width], Distribution::Default, &device);
            let mut sink = None;
            Box::new(move || {
                for _ in 0..PASSES_PER_ITERATION {
                    sink = Some(stack.forward(input.clone()));
                }
            })
        }
        Architecture::QkRmsNorm => {
            let shape = networks::QkRmsNormBlockShape {
                batch: batch.min(64),
                seq,
                dim: width,
                expansion,
                depth,
                ..Default::default()
            };
            let stack = shape.init(&device);
            let input = Tensor::<3>::random(
                [shape.batch, shape.seq, shape.dim],
                Distribution::Default,
                &device,
            );
            let mut sink = None;
            Box::new(move || {
                for _ in 0..PASSES_PER_ITERATION {
                    sink = Some(stack.forward(input.clone()));
                }
            })
        }
        Architecture::ContrastiveHead => {
            let shape = networks::ContrastiveHeadShape {
                batch,
                width,
                embed: env_usize("BLAZE_EMBED", 768),
                depth,
            };
            let head = shape.init(&device);
            let input = Tensor::<2>::random([batch, width], Distribution::Default, &device);
            let mut sink = None;
            Box::new(move || {
                for _ in 0..PASSES_PER_ITERATION {
                    sink = Some(head.forward(input.clone()));
                }
            })
        }
        Architecture::MoeGate => {
            let shape = networks::MoeGateShape {
                batch,
                width,
                experts: env_usize("BLAZE_EXPERTS", 4),
                expansion,
                depth,
            };
            let stack = shape.init(&device);
            let input = Tensor::<2>::random([batch, width], Distribution::Default, &device);
            let mut sink = None;
            Box::new(move || {
                for _ in 0..PASSES_PER_ITERATION {
                    sink = Some(stack.forward(input.clone()));
                }
            })
        }
        Architecture::SharedTrunk => {
            // `heads` is read here rather than taken from a shared config
            // because this crate sits outside the workspace and has no
            // WorkloadConfig — same pattern as MoeGate's `experts` above, and
            // the default MUST match the bench's (`SharedTrunkShape::default`,
            // 2). A default that drifts between the two arms does not present
            // as an error, it presents as a patch-overhead figure.
            let shape = networks::SharedTrunkShape {
                batch,
                width,
                heads: env_usize("BLAZE_HEADS", 2),
                expansion,
                depth,
            };
            let stack = shape.init(&device);
            let input = Tensor::<2>::random([batch, width], Distribution::Default, &device);
            let mut sink = None;
            Box::new(move || {
                for _ in 0..PASSES_PER_ITERATION {
                    sink = Some(stack.forward(input.clone()));
                }
            })
        }
        Architecture::AlignedNormGelu => {
            let shape = networks::AlignedNormGeluShape {
                batch,
                width,
                depth,
                ..Default::default()
            };
            let stack = shape.init(&device);
            let input = Tensor::<2>::random([batch, width], Distribution::Default, &device);
            let mut sink = None;
            Box::new(move || {
                for _ in 0..PASSES_PER_ITERATION {
                    sink = Some(stack.forward(input.clone()));
                }
            })
        }
    };

    let sync = |device: &Device| {
        device.flush();
        device
            .sync()
            .expect("device sync failed — this makes the measurement invalid, not slow");
    };

    // Total-wall-clock mode, for the head-to-head against adaptive.
    //
    // Deliberately has NO warm-up. The comparison it feeds asks what a user
    // actually waits for, and a user does not get to discard their first
    // iterations. Charging Blaze its selection cost while letting the stock arm
    // warm up for free would be exactly the kind of quiet thumb on the scale
    // that makes a benchmark worthless.
    if let Ok(steps) = std::env::var("BLAZE_TOTAL_STEPS") {
        let steps: usize = steps.parse().unwrap_or(300);
        let started = Instant::now();
        for _ in 0..steps {
            forward();
            sync(&device);
        }
        let elapsed = started.elapsed();
        println!(
            "TOTAL build=stock arch={} steps={steps} elapsed_s={:.4}",
            architecture.name(),
            elapsed.as_secs_f64()
        );
        return;
    }

    for _ in 0..warmup {
        forward();
        sync(&device);
    }

    let mut durations = Vec::with_capacity(samples * rounds);
    for _ in 0..(samples * rounds) {
        let start = Instant::now();
        forward();
        sync(&device);
        durations.push(start.elapsed());
    }

    let mut ms: Vec<f64> = durations
        .iter()
        .map(|d| d.as_secs_f64() * 1e3)
        .collect();
    ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let median = if ms.len() % 2 == 0 {
        (ms[ms.len() / 2 - 1] + ms[ms.len() / 2]) / 2.0
    } else {
        ms[ms.len() / 2]
    };
    // Half the p5–p95 spread, matching blaze-core's `robust_band_pct`. Min/max
    // was tried and rejected: with a few dozen samples the extremes are
    // unstable, and it once reported ±8.5% on a run whose interquartile spread
    // was 1.5%.
    let p = |q: f64| ms[((q * (ms.len() - 1) as f64).round() as usize).min(ms.len() - 1)];
    let band = (p(0.95) - p(0.05)) / 2.0 / median * 100.0;

    println!(
        "RESULT build=stock arch={} median_ms={median:.6} band_pct={band:.4} n={}",
        architecture.name(),
        ms.len()
    );
}
