//! Real training workloads shared verbatim by `blaze-bench` and `blaze-baseline`.

pub mod adapters;
pub mod load_training_datasets;
pub mod models;
pub mod parse_training_cli_args;
pub mod run_two_phase_training_loop;
pub mod schedule_learning_rate;
pub mod write_jsonl_training_trace;

use parse_training_cli_args::TrainingArguments;
use run_two_phase_training_loop::{RunOutcome, TrainingObserver};
use write_jsonl_training_trace::TraceWriter;

/// Build the workload, execute training, print a human summary, and return metrics.
///
/// Both `blaze-bench` and `blaze-baseline` invoke this identical function,
/// differing only in the [`TrainingObserver`] passed in and the Burn source
/// (`burn-blaze` vs. `burn-stock`).
pub fn run_training_job(
    arguments: &TrainingArguments,
    device: &burn::prelude::Device,
    observer: &mut dyn TrainingObserver,
) -> Result<RunOutcome, String> {
    let (mut workload, schedule) = adapters::build(arguments, device)?;

    let mut trace = match arguments.trace.as_ref() {
        Some(path) => TraceWriter::create(path)?,
        None => TraceWriter::none(),
    };

    println!();
    println!("  workload   {}", workload.describe());
    println!("  arm        {}", arguments.arm);
    println!(
        "  trace      {}",
        match arguments.trace.as_ref() {
            Some(path) => path.display().to_string(),
            None => "none — nothing will be written".into(),
        }
    );

    let outcome = run_two_phase_training_loop::run(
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
                "  (SLICES OVERLAP — fewer than 200 window steps)"
            } else {
                ""
            }
        );
    }
    if let Some(loss) = outcome.final_loss {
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
                ("deterministic", write_jsonl_training_trace::flag(identical)),
                ("values", write_jsonl_training_trace::count(first.len())),
                ("differing", write_jsonl_training_trace::count(differing)),
            ],
        );
        trace.finish();
        if !identical {
            return Err(format!(
                "the verification probe is not deterministic — {differing} of {} values changed \
                 between two consecutive calls on frozen weights and a fixed batch",
                first.len()
            ));
        }
    }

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
