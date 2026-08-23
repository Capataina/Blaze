//! blaze-bench — the v1 feasibility rig.
//!
//! One question, and nothing else: on this machine, does an alternative fusion
//! plan ever beat the plan Burn picks, by more than the measurement noise?
//!
//! # Why this is driven by a `burn.toml` and environment variables
//!
//! Burn's configuration is a process-global singleton — `BurnConfig::set`
//! panics on a second call, and `config()` caches it thread-locally on first
//! read. A fusion plan therefore **cannot be switched inside one process**.
//!
//! That is not an obstacle to route around, it is the shape of the experiment:
//! each configuration is a separate process invocation, and the driver script
//! alternates between them round by round so thermal drift is spread evenly
//! rather than punishing whichever configuration runs last.
//!
//! # Three modes, because observing changes the measurement
//!
//! ```text
//!   measure   the default. Every log sink shut, times the workload
//!   inspect   fusion logger on, reports which plan ran, times NOTHING
//!   verify    runs the network on real data and fingerprints the output,
//!             so a faster plan can be shown to compute the same thing
//! ```
//!
//! `inspect` and `measure` are separate runs on purpose: enabling stdout
//! logging inside the timed region moved the median by 40% and tripled the
//! noise band the first time it was tried.

mod measure_execution_timing;
mod networks;
mod render_terminal_output;
mod summarise_timing_samples;
mod verify_numerical_equivalence;

use burn::prelude::*;
use burn::tensor::Distribution;
use networks::MultiLayerPerceptronShape;
use render_terminal_output as ui;

fn env_usize(key: &str, default: usize) -> usize {
    std::env::var(key)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

/// Forward passes per timed iteration.
///
/// One pass was too small a unit: fixed per-iteration overhead (the flush, the
/// sync, the dispatch round trip) was a visible fraction of it, which dilutes
/// exactly the differences the experiment is trying to resolve. Five passes
/// per sample pushes the measured work well clear of that floor while keeping
/// each sample short enough that a thermal excursion spoils one sample rather
/// than the whole run.
const PASSES_PER_ITERATION: usize = 5;

fn main() {
    let label = std::env::var("BLAZE_LABEL").unwrap_or_else(|_| "default".into());
    let mode = std::env::var("BLAZE_MODE").unwrap_or_else(|_| "measure".into());
    // Which architecture to exercise. `mlp` is the residual feed-forward
    // stack; `chain` is the pure elementwise chain built to isolate fusion
    // size from matmul cost.
    let network = std::env::var("BLAZE_NETWORK").unwrap_or_else(|_| "mlp".into());
    let quiet = std::env::var("BLAZE_QUIET").is_ok();

    let warmup = env_usize("BLAZE_WARMUP", 20);
    let samples = env_usize("BLAZE_SAMPLES", 40);
    let batch = env_usize("BLAZE_BATCH", 256);

    let shape = MultiLayerPerceptronShape {
        width: env_usize("BLAZE_WIDTH", 1024),
        depth: env_usize("BLAZE_DEPTH", 8),
        expansion: env_usize("BLAZE_EXPANSION", 4),
        ..Default::default()
    };

    if !quiet {
        ui::banner();
        ui::section("Environment");
        ui::kv("config label", &label);
        ui::kv("mode", &mode);
        ui::kv("backend", "Metal via burn-dispatch (MslCompiler)");
        ui::kv("burn", "0.22.0-pre.2 @ 2c06be35 (2026-08-21)");
        ui::kv(
            "autotune level",
            &std::env::var("CUBECL_AUTOTUNE_LEVEL").unwrap_or_else(|_| "<unset — default>".into()),
        );
    }

    let device = Device::metal(DeviceKind::DefaultDevice);

    if mode == "verify" {
        run_verification(&network, &shape, batch, &device, quiet);
        return;
    }

    // ------------------------------------------------------------- workload
    if !quiet {
        ui::section("Network under test");
        ui::kv("batch", &batch.to_string());
        ui::kv("passes per sample", &PASSES_PER_ITERATION.to_string());
        if network == "mlp" {
            ui::kv("architecture", "residual feed-forward MLP");
            ui::kv("graph", &shape.describe());
            ui::kv("depth", &shape.depth.to_string());
            ui::kv("width", &shape.width.to_string());
            ui::kv("expansion", &shape.expansion.to_string());
            ui::kv("~ops per pass", &shape.approximate_op_count().to_string());
        }
    }

    // Seeded so the network is bit-identical across processes. Two runs that
    // differ because they are different networks would compare nothing.
    device.seed(0xB1A2E_5EED);

    // Boxed closure so both architectures share one measurement path. Sharing
    // it matters more than the indirection costs: a second timing loop would
    // be a second protocol, and numbers taken under two protocols cannot be
    // compared with each other.
    let mut sink: Option<Tensor<2>> = None;
    let mut run_iteration: Box<dyn FnMut()> = match network.as_str() {
        "chain" => {
            let chain_shape = networks::ElementwiseChainShape {
                batch,
                width: env_usize("BLAZE_WIDTH", 1024),
                depth: env_usize("BLAZE_DEPTH", 16),
            };
            if !quiet {
                ui::kv("architecture", "elementwise chain (no matmuls)");
                ui::kv("graph", &chain_shape.describe());
                ui::kv("elementwise ops", &chain_shape.op_count().to_string());
            }
            let chain = chain_shape.init(&device);
            let input = Tensor::<2>::random(
                [chain_shape.batch, chain_shape.width],
                Distribution::Default,
                &device,
            );
            Box::new(move || {
                for _ in 0..PASSES_PER_ITERATION {
                    sink = Some(chain.forward(input.clone()));
                }
            })
        }
        "attention" => {
            let at = networks::AttentionBlockShape {
                batch: env_usize("BLAZE_BATCH", 8),
                seq: env_usize("BLAZE_SEQ", 256),
                dim: env_usize("BLAZE_WIDTH", 256),
                depth: env_usize("BLAZE_DEPTH", 4),
            };
            if !quiet {
                ui::kv("architecture", "attention — nested matmuls + softmax");
                ui::kv("graph", &at.describe());
                ui::kv("~ops per pass", &at.op_count().to_string());
            }
            let stack = at.init(&device);
            let input =
                Tensor::<3>::random([at.batch, at.seq, at.dim], Distribution::Default, &device);
            let mut sink3: Option<Tensor<3>> = None;
            Box::new(move || {
                for _ in 0..PASSES_PER_ITERATION {
                    sink3 = Some(stack.forward(input.clone()));
                }
            })
        }
        "cnn" => {
            let cn = networks::ConvolutionalNetworkShape {
                batch: env_usize("BLAZE_BATCH", 64),
                size: env_usize("BLAZE_WIDTH", 64),
                channels: env_usize("BLAZE_CHANNELS", 32),
                depth: env_usize("BLAZE_DEPTH", 3),
            };
            if !quiet {
                ui::kv("architecture", "convolutional — layout + spatial fusion");
                ui::kv("graph", &cn.describe());
                ui::kv("depth used", &cn.depth.min(cn.max_useful_depth()).max(1).to_string());
                ui::kv("~ops per pass", &cn.op_count().to_string());
            }
            let net = cn.init(&device);
            let input = Tensor::<4>::random(
                [cn.batch, 1, cn.size, cn.size],
                Distribution::Default,
                &device,
            );
            let mut sink4: Option<Tensor<4>> = None;
            Box::new(move || {
                for _ in 0..PASSES_PER_ITERATION {
                    sink4 = Some(net.forward(input.clone()));
                }
            })
        }
        _ => {
            let model = shape.init(&device);
            let input = Tensor::<2>::random(
                [batch, shape.input_features],
                Distribution::Default,
                &device,
            );
            Box::new(move || {
                for _ in 0..PASSES_PER_ITERATION {
                    sink = Some(model.forward(input.clone()));
                }
            })
        }
    };

    // ------------------------------------------------------------- the probe
    //
    // Can a fusion plan be switched INSIDE one process?
    //
    // This decides blaze-core's whole architecture. The veto mask is a plain
    // atomic with a setter, so flipping it is trivially possible — but Burn
    // caches fusion plans per graph, and if flipping the mask does not force
    // re-exploration then the process keeps executing the OLD plan while the
    // mask says otherwise. That failure is silent, and it is the same
    // "timing twins" trap that has already produced two false results here.
    //
    // The test is decisive rather than suggestive: we know from cross-process
    // runs what these two plans cost (mask 0 ~43.1 ms, mask 50 ~41.5 ms on
    // attention). If flipping in-process reproduces that gap, switching works.
    // If all phases measure the same, the plan is cached and the core must
    // orchestrate processes instead.
    if mode == "probe" {
        ui::section("Probe — can a plan be switched inside one process?");

        let probe_warmup = env_usize("BLAZE_PROBE_WARMUP", 15);
        let probe_samples = env_usize("BLAZE_PROBE_SAMPLES", 25);
        let mask_a: u64 = env_usize("BLAZE_PROBE_MASK_A", 0) as u64;
        let mask_b: u64 = env_usize("BLAZE_PROBE_MASK_B", 50) as u64;

        ui::kv("mask A", &mask_a.to_string());
        ui::kv("mask B", &mask_b.to_string());
        ui::kv("phases", "A -> B -> A -> B, alternating");
        println!();

        let mut phases: Vec<(u64, f64)> = Vec::new();
        for round in 0..4 {
            let mask = if round % 2 == 0 { mask_a } else { mask_b };
            burn_fusion::blaze_plan_control::set_veto_mask(mask);
            // Setting the mask alone changes nothing: Burn explores a graph
            // once and then serves the cached plan forever. Bumping the
            // generation makes every subsequent lookup miss, which is what
            // actually forces a re-exploration under the new mask.
            burn_fusion::blaze_plan_control::bump_plan_generation();

            // Warm up AFTER the switch: if a re-exploration is going to
            // happen at all, this is where it happens, and timing it would
            // otherwise capture the exploration cost rather than the plan.
            measure_execution_timing::run_warmup_iterations(
                &device,
                probe_warmup,
                &mut run_iteration,
            );
            let s = measure_execution_timing::collect_timing_samples(
                &device,
                "probe",
                probe_samples,
                &mut run_iteration,
            );
            let med = s.median_ms();
            println!(
                "  phase {}  mask={:<4}  median {:>9.3} ms   band ±{:.2}%",
                round + 1,
                mask,
                med,
                s.robust_band_pct()
            );
            phases.push((mask, med));
        }

        // Compare the two mask groups. A real switch shows a consistent gap
        // between them; a cached plan shows all four phases agreeing.
        let a: Vec<f64> = phases.iter().filter(|(m, _)| *m == mask_a).map(|(_, v)| *v).collect();
        let b: Vec<f64> = phases.iter().filter(|(m, _)| *m == mask_b).map(|(_, v)| *v).collect();
        let mean = |v: &Vec<f64>| v.iter().sum::<f64>() / v.len().max(1) as f64;
        let (ma, mb) = (mean(&a), mean(&b));
        let gap = (mb - ma) / ma * 100.0;

        println!();
        ui::stat_row("mask A mean", ma, "ms");
        ui::stat_row("mask B mean", mb, "ms");
        ui::stat_row("gap", gap, "%");
        println!();

        // 1% is well above the ~0.5% band these workloads measure at, and well
        // below the ~4% the plans are known to differ by cross-process.
        if gap.abs() > 1.0 {
            ui::ok("IN-PROCESS SWITCHING WORKS — the plan changed when the mask did.");
            println!(
                "{}    blaze-core can interleave candidates within one process.{}",
                render_terminal_output::DIM,
                render_terminal_output::RESET
            );
        } else {
            ui::fail("NO SWITCH — all phases agree, so the plan is cached and the mask is inert.");
            println!(
                "{}    blaze-core must orchestrate processes, or invalidate Burn's fusion cache.{}",
                render_terminal_output::DIM,
                render_terminal_output::RESET
            );
        }
        return;
    }

    if mode == "inspect" {
        ui::section("Plan readback — Burn's own fusion log follows");
        println!();
        measure_execution_timing::run_warmup_iterations(&device, 3, &mut run_iteration);
        println!();
        ui::ok("Plan logged above. Timing is deliberately NOT done in this mode.");
        return;
    }

    // ---------------------------------------------------------- measurement
    if !quiet {
        ui::section("Measurement");
        ui::kv("warm-up (discarded)", &warmup.to_string());
        ui::kv("samples", &samples.to_string());
    }

    measure_execution_timing::run_warmup_iterations(&device, warmup, &mut run_iteration);
    let s = measure_execution_timing::collect_timing_samples(
        &device,
        &label,
        samples,
        &mut run_iteration,
    );

    if !quiet {
        println!();
        ui::stat_row("median", s.median_ms(), "ms");
        ui::stat_row("p05", s.percentile_ms(5.0), "ms");
        ui::stat_row("p95", s.percentile_ms(95.0), "ms");
        println!();
        ui::stat_row("robust band (±)", s.robust_band_pct(), "%");
        ui::stat_row("IQR (of median)", s.iqr_pct(), "%");
        println!();
        ui::verdict_band(s.robust_band_pct(), s.iqr_pct());
    }

    // One machine-readable line so the alternating driver can aggregate across
    // processes. Deliberately the only structured output in the rig — full
    // per-iteration records are a later concern, once the gate is answered.
    println!(
        "RESULT label={} median_ms={:.6} p05_ms={:.6} p95_ms={:.6} iqr_pct={:.4} band_pct={:.4} n={} passes={}",
        s.label,
        s.median_ms(),
        s.percentile_ms(5.0),
        s.percentile_ms(95.0),
        s.iqr_pct(),
        s.robust_band_pct(),
        s.len(),
        PASSES_PER_ITERATION,
    );
}

/// Fingerprint one forward pass so two fusion plans can be compared for
/// *sameness of result*, not just speed.
///
/// This is the check that separates "this partition is faster" from "this
/// partition is faster because it is computing something else". A fused kernel
/// legitimately rounds differently from an unfused one — values kept in
/// registers avoid a round trip through memory — so the bar is *rounding-scale
/// agreement*, not byte equality. What must match exactly is the per-row
/// argmax, because that is the answer a user acts on.
fn run_verification(
    network: &str,
    shape: &MultiLayerPerceptronShape,
    batch: usize,
    device: &Device,
    quiet: bool,
) {
    // Seeded identically across processes so the *weights* are the same and
    // the only thing differing between runs is the fusion plan.
    device.seed(0xB1A2E_5EED);

    let (values, row_len, graph) = match network {
        "attention" => {
            let at = networks::AttentionBlockShape {
                batch: env_usize("BLAZE_BATCH", 8),
                seq: env_usize("BLAZE_SEQ", 256),
                dim: env_usize("BLAZE_WIDTH", 256),
                depth: env_usize("BLAZE_DEPTH", 4),
            };
            let stack = at.init(device);
            let input =
                Tensor::<3>::random([at.batch, at.seq, at.dim], Distribution::Default, device);
            let out = stack.forward(input);
            let dim = at.dim;
            (
                out.into_data().iter::<f32>().collect::<Vec<f32>>(),
                dim,
                at.describe(),
            )
        }
        "chain" => {
            let cs = networks::ElementwiseChainShape {
                batch,
                width: env_usize("BLAZE_WIDTH", 1024),
                depth: env_usize("BLAZE_DEPTH", 16),
            };
            let chain = cs.init(device);
            let input =
                Tensor::<2>::random([cs.batch, cs.width], Distribution::Default, device);
            let out = chain.forward(input);
            let w = cs.width;
            (
                out.into_data().iter::<f32>().collect::<Vec<f32>>(),
                w,
                cs.describe(),
            )
        }
        _ => {
            let model = shape.init(device);
            let input = Tensor::<2>::random(
                [batch, shape.input_features],
                Distribution::Default,
                device,
            );
            let out = model.forward(input);
            let c = shape.classes;
            (
                out.into_data().iter::<f32>().collect::<Vec<f32>>(),
                c,
                shape.describe(),
            )
        }
    };

    let fp = verify_numerical_equivalence::fingerprint_values(&values, row_len);

    if !quiet {
        ui::section("Numerical fingerprint");
        ui::kv("network", network);
        ui::kv("graph", &graph);
        ui::kv("values", &values.len().to_string());
        println!();
        ui::stat_row("logit sum", fp.sum, "");
        ui::stat_row("mean |logit|", fp.mean_abs, "");
        ui::stat_row("max |logit|", fp.max_abs, "");
        ui::kv("all finite", if fp.all_finite { "yes" } else { "NO" });
        println!();
        ui::kv(
            "predictions (first 16)",
            &fp.predictions
                .iter()
                .take(16)
                .map(|p| p.to_string())
                .collect::<Vec<_>>()
                .join(" "),
        );
    }

    // Machine-readable, so the driver can compare fingerprints across the
    // fusion configurations without re-deriving them.
    let pred_digest: i64 = fp
        .predictions
        .iter()
        .enumerate()
        .map(|(i, p)| (i as i64 + 1) * (p + 1))
        .sum();
    println!(
        "FINGERPRINT sum={:.9} mean_abs={:.9} max_abs={:.9} pred_digest={} finite={} n={}",
        fp.sum,
        fp.mean_abs,
        fp.max_abs,
        pred_digest,
        fp.all_finite,
        fp.predictions.len()
    );
}
