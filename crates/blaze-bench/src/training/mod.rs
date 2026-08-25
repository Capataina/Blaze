//! Real training workloads — the project's first backward pass.
//!
//! Everything in `networks/` is a forward graph with random weights, chosen for
//! the fusion problem it poses. This tree is the other thing: three models that
//! actually train, on real datasets, with a real loss, real gradients and a real
//! Adam step, so the planner can be judged on the loop it advertises itself as
//! living inside rather than on a benchmark harness.
//!
//! # This whole tree is shared by source with `blaze-baseline`
//!
//! ```ignore
//! #[path = "../../blaze-bench/src/training/mod.rs"]
//! mod training;
//! ```
//!
//! Two crates named `burn` at different paths cannot coexist in one dependency
//! graph, so the stock arm is a separate binary compiled against pristine Burn.
//! Sharing the training code **by source** is what makes the two arms the same
//! program: if the models, the data order or the loop differed at all, every
//! comparison between them would be meaningless while still looking reasonable.
//!
//! The constraint that follows binds every file here: **nothing in this tree may
//! reference `blaze-core`, `blaze-burn`, `burn_fusion` or the patch.** Pristine
//! Burn has none of them. The planner reaches the loop through
//! [`run_hand_rolled_training_loop::TrainingObserver`], which is implemented in
//! `comparisons/train_real_workload.rs` on the Blaze side and by
//! `StockArmObserver` on the stock side.
//!
//! ```text
//!   parse_training_arguments      the CLI both binaries share
//!   load_real_datasets            MNIST and tiny-Shakespeare, on the host
//!   define_real_training_models   the three trainable models
//!   build_trainable_workloads     one training step, per architecture
//!   run_hand_rolled_training_loop the loop, the two phases, the observer seam
//!   write_training_trace          JSON Lines, written as the run happens
//! ```

pub mod build_trainable_workloads;
pub mod define_real_training_models;
pub mod load_real_datasets;
pub mod parse_training_arguments;
pub mod run_hand_rolled_training_loop;
pub mod schedule_learning_rate;
pub mod write_training_trace;

use parse_training_arguments::TrainingArguments;
use run_hand_rolled_training_loop::{RunOutcome, TrainingObserver};
use write_training_trace::TraceWriter;

/// Build the workload, run it, print a human summary, and hand back the result.
///
/// Both binaries call exactly this, differing only in the observer they pass.
/// Keeping the assembly here rather than in each `main` is what stops the two
/// arms drifting in some detail nobody would notice — a different trace path
/// convention, a summary line printed from one and not the other.
pub fn run_training_job(
    arguments: &TrainingArguments,
    device: &burn::prelude::Device,
    observer: &mut dyn TrainingObserver,
) -> Result<RunOutcome, String> {
    let (mut workload, schedule) = build_trainable_workloads::build(arguments, device)?;

    let mut trace = match arguments.trace.as_ref() {
        Some(path) => TraceWriter::create(path)?,
        None => TraceWriter::none(),
    };

    println!();
    println!("  workload   {}", workload.describe());
    println!("  arm        {}", arguments.arm);
    // Deliberately not `observer.describe()`: called here it would report the
    // planner's state before a single step has run, which reads as a verdict
    // and is only ever "Discovering". The real description is printed after the
    // run, where it has something to describe.
    println!("  trace      {}", match arguments.trace.as_ref() {
        Some(path) => path.display().to_string(),
        None => "none — nothing will be written".into(),
    });

    let outcome = run_hand_rolled_training_loop::run(
        workload.as_mut(),
        observer,
        arguments,
        &schedule,
        &mut trace,
    )?;

    println!();
    println!(
        "  {} steps · phase A {} steps in {:.3} s{}",
        outcome.steps,
        outcome.phase_a_steps,
        outcome.phase_a_seconds,
        if outcome.phase_a_gave_up {
            " (CAPPED — the fee is a lower bound)"
        } else {
            ""
        }
    );
    if outcome.window_steps > 0 {
        println!(
            "  window     {} steps in {:.3} s · {:.3} ms/step median · band ±{:.2}%",
            outcome.window_steps,
            outcome.window_seconds,
            outcome.window_median_ms,
            outcome.window_band_pct
        );
        println!(
            "  drift      first 100 {:.3} ms vs last 100 {:.3} ms{}",
            outcome.first_hundred_ms,
            outcome.last_hundred_ms,
            if outcome.drift_slices_overlap {
                "  (SLICES OVERLAP — fewer than 200 window steps, so this \
                 understates drift and can read as perfect stability)"
            } else {
                ""
            }
        );
    }
    if let Some(loss) = outcome.final_loss {
        // The accuracy is suppressed on a reconstruction objective, exactly as
        // the trace suppresses it. The trace was filtered and this line was
        // not, so the autoencoder printed `accuracy 0.0%` — which is precisely
        // what a broken classifier prints, and it is the surface an operator
        // actually reads while the run is happening.
        println!(
            "  final      loss {loss:.4}{}",
            outcome
                .final_accuracy
                .filter(|_| !arguments.architecture.is_reconstruction())
                .map(|a| format!(" · accuracy {:.1}%", a * 100.0))
                .unwrap_or_default()
        );
    }
    println!("  {}", observer.describe());

    // The probe's determinism, observed rather than asserted.
    //
    // `verify_settled_choice` calls the probe twice and attributes any
    // difference between the two results to the fusion plan. That rests
    // entirely on the probe being a deterministic function of fixed state, and
    // until this check existed the contract was guaranteed only by
    // construction — no dropout in any model, a fixed batch, frozen weights.
    //
    // Construction is not observation, and the cost of the gap is asymmetric.
    // The gate has never fired on a real run, because the planner has so far
    // kept the framework's plan on every architecture; the first execution of
    // this path will therefore be inside somebody's protocol run. A probe that
    // is not deterministic does not fail there as a probe — it is reported as
    // "the probe is not a deterministic function of fixed state", or worse
    // surfaces as a rejection blamed on the planner, which is a false
    // accusation aimed at the wrong component.
    //
    // Smoke only. It is two extra forward passes and a readback, which is
    // exactly the kind of thing that must not happen inside a measured run.
    if arguments.smoke {
        let (first, first_row) = workload.probe();
        let (second, second_row) = workload.probe();
        let identical = first_row == second_row && first == second;
        let differing = first
            .iter()
            .zip(second.iter())
            .filter(|(a, b)| a != b)
            .count();
        println!(
            "  probe      {} — {} values, row {}{}",
            if identical {
                "DETERMINISTIC"
            } else {
                "NOT DETERMINISTIC"
            },
            first.len(),
            first_row,
            if identical {
                String::new()
            } else {
                format!(", {differing} values differ between two consecutive calls")
            }
        );
        trace.write(
            "probe_check",
            &[
                ("deterministic", write_training_trace::flag(identical)),
                ("values", write_training_trace::count(first.len())),
                ("differing", write_training_trace::count(differing)),
            ],
        );
        trace.finish();
        if !identical {
            return Err(format!(
                "the verification probe is not deterministic — {differing} of {} values                  changed between two consecutive calls on frozen weights and a fixed                  batch. The equivalence gate rests on this and would report the                  difference as the planner having changed an answer.",
                first.len()
            ));
        }
    }

    // The machine-readable line, matching the convention every other branch in
    // this crate uses: one grep-able line per process, because the comparison
    // happens across processes and cannot happen any other way.
    println!(
        "TRAIN arch={} arm={} repeat={} steps={} fee_s={:.4} window_steps={} \
         window_s={:.4} median_ms={:.4} band_pct={:.4} smoke={}",
        arguments.architecture.name(),
        arguments.arm,
        arguments.repeat,
        outcome.steps,
        outcome.phase_a_seconds,
        outcome.window_steps,
        outcome.window_seconds,
        outcome.window_median_ms,
        outcome.window_band_pct,
        arguments.smoke,
    );

    Ok(outcome)
}
