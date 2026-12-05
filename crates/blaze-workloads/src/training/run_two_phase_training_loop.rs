//! The training loop, and the phase structure the measurement protocol needs.
//!
//! # An ordinary loop is the product claim
//!
//! Nothing here applies a candidate, times a plan, or interleaves anything. It
//! gathers a batch, trains on it, synchronises, and repeats. That is the whole
//! point: the planner has to work inside a loop it does not control, and a loop
//! written to help it would prove nothing about the case the project is
//! actually arguing for.
//!
//! The one thing this loop does on the planner's behalf is **poll**. After each
//! step's sync it asks the observer whether anything happened, and the observer
//! — on the Blaze arm — is what drives the equivalence gate. On the stock arm
//! the observer does nothing, and the two binaries still run this same file.
//!
//! # Two phases, because the cost has two halves with opposite characters
//!
//! ```text
//!   total(N) = fee  +  settled_rate x N
//!              ^^^     ^^^^^^^^^^^^
//!              paid    paid every step, forever
//!              once
//! ```
//!
//! Those want measuring under different conditions, so the run has two spans:
//!
//! **Phase A** runs until the arm's own condition is met. On the Blaze arm that
//! is the planner reaching `Settled` with its verdict in — and the whole span is
//! *timed in full*, because it **is** the fee. Selection's cost is discovery,
//! sampling under suboptimal candidates and the switches themselves, and a
//! measurement that discarded any of it would be reporting the flattering
//! number. On a stock arm there is nothing to settle, so phase A is an untimed
//! warm-up that ends when per-step time stabilises.
//!
//! **Phase B** is the measurement window: a fixed number of seconds of
//! steady-state training, with every step's duration recorded at full
//! resolution. Full resolution rather than a summary because the forecast's
//! uncertainty envelope is the measured wobble, and a mean cannot be
//! un-averaged.
//!
//! # The stability rule is borrowed rather than invented
//!
//! Phase A's stock-arm condition compares the mean of the last eight step
//! intervals against the eight before them and calls it stable within 10%. That
//! is the same rule `blaze-burn`'s planner uses to leave its own warming state,
//! and it is deliberately the same: if the two arms decided "warm" by different
//! rules, the spans being compared would not be the same kind of span.

use super::adapters::{StepMetrics, TrainableWorkload};
use super::parse_training_cli_args::{RunLength, TrainingArguments};
use super::schedule_learning_rate::LearningRateSchedule;
use super::write_jsonl_training_trace::{TraceWriter, count, flag, number, text};
use std::time::Instant;

/// Step intervals per stability window.
const STABILITY_WINDOW: usize = 8;
/// Percentage change between consecutive windows that counts as settled.
const STABILITY_TOLERANCE_PCT: f64 = 10.0;
/// Phase A gives up waiting after this many steps and proceeds anyway, saying
/// so. A run that waited forever for a condition that never arrives is a hung
/// protocol, and an unbounded wait is how one arm silently costs an evening.
///
/// Overridable per run via `BLAZE_TRAIN_MAX_FEE_STEPS`, because the wait a plan
/// space needs scales with its boundary count and the default was measured to
/// sit exactly on the boundary: attention@256's ~100-candidate space settled at
/// 3,552–3,612 steps — inside the cap by a whisker across three repeats — and
/// attention@257's needed more, hit the cap mid-Sampling, and its "window" mixed
/// rotating candidates into a 179% band (2026-08-25). A run that gives up still
/// says so (`fee_is_lower_bound`), but a raised cap is what turns that report
/// back into a measurement.
const PHASE_A_MAX_STEPS: usize = 4_000;
/// …and after this long, whichever comes first. The step cap alone is not
/// enough: 4,000 steps is seconds on the chain and many minutes on the MLP.
/// Overridable via `BLAZE_TRAIN_MAX_FEE_SECONDS`, same reasoning as the steps.
const PHASE_A_MAX_SECONDS: f64 = 240.0;

fn phase_a_max_steps() -> usize {
    std::env::var("BLAZE_TRAIN_MAX_FEE_STEPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(PHASE_A_MAX_STEPS)
}

fn phase_a_max_seconds() -> f64 {
    std::env::var("BLAZE_TRAIN_MAX_FEE_SECONDS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(PHASE_A_MAX_SECONDS)
}

/// Readback cadence outside the measurement window.
const READBACK_EVERY_OUTSIDE_WINDOW: usize = 10;
/// Readback cadence inside it.
///
/// Sparser, because a readback is a device round trip inside the region being
/// timed. Not zero, because a window with no loss figure at all cannot show
/// that training was still progressing while it was measured — and every step
/// line carries `readback`, so the paying steps are excludable rather than
/// invisible.
const READBACK_EVERY_INSIDE_WINDOW: usize = 200;

/// What the loop tells the observer about where it stands.
pub struct PhaseSignals {
    pub step: usize,
    /// Whether the shared stability rule currently says the process is warm.
    ///
    /// One reduced flag rather than the raw intervals. The intervals were
    /// handed over whole at first, so an observer could apply its own rule —
    /// and neither observer wanted to, which is the point: if the two arms
    /// decided "warm" by different rules, the spans being compared would not be
    /// the same kind of span. An observer that genuinely needs a second opinion
    /// can have the slice back; until one does, this is the contract.
    pub stable: bool,
}

/// One thing worth a timestamped line in the trace.
pub struct TraceEvent {
    pub label: String,
    pub detail: String,
}

impl TraceEvent {
    pub fn new(label: impl Into<String>, detail: impl Into<String>) -> Self {
        Self {
            label: label.into(),
            detail: detail.into(),
        }
    }
}

/// The arm-specific half of a run.
///
/// This trait is the entire reason one training loop can serve two binaries
/// compiled against two different Burns. `blaze-bench` supplies an observer
/// that drives the adaptive planner and its equivalence gate; `blaze-baseline`
/// supplies one that does nothing, because pristine Burn has no planner to
/// drive. Neither binary's copy of the loop differs by a line.
pub trait TrainingObserver {
    /// Called once, before the first step runs.
    ///
    /// The arm's chance to touch process-global framework state while nothing
    /// has executed yet — engaging the planner, forcing a plan, arming a
    /// structural recording. It exists because "before any execution" is a
    /// genuinely different moment from "at step 0": Burn performs its main
    /// exploration *during* the first step, so anything armed after it has
    /// already missed what it came to observe. That defect has been paid for
    /// once here, in the planner's merge recorder.
    fn before_first_step(&mut self) {}

    /// Called after every step's sync.
    ///
    /// `probe` runs one forward pass on a fixed batch with frozen weights and
    /// returns the flattened output with the length of one logical row. It is
    /// supplied as a closure rather than the workload itself so that this trait
    /// stays free of Burn types — the baseline cannot name them.
    fn observe(
        &mut self,
        signals: &PhaseSignals,
        probe: &mut dyn FnMut() -> (Vec<f32>, usize),
    ) -> Vec<TraceEvent>;

    /// Whether the fee span is over and the measurement window may start.
    fn phase_a_complete(&mut self, signals: &PhaseSignals) -> bool;

    /// Arm-specific fields for the summary line — the settle step, the planner's
    /// decision, the equivalence verdict.
    fn summary_fields(&self) -> Vec<(String, String)>;

    /// One line for the terminal at the end of the run.
    fn describe(&self) -> String;
}

/// An observer for an arm that has nothing to observe.
///
/// Phase A ends when the borrowed stability rule says the process is warm.
/// Deliberately the same rule the planner uses, so the stock arm's warm-up and
/// the Blaze arm's warming period are the same kind of span.
//
// Dead in `blaze-bench` and alive in `blaze-baseline`, because this file is one
// source compiled into two binaries and only the stock one constructs it. The
// allow is the cost of that sharing, and the sharing is what makes the two arms
// the same program.
#[allow(dead_code)]
pub struct StockArmObserver;

impl TrainingObserver for StockArmObserver {
    fn observe(
        &mut self,
        _signals: &PhaseSignals,
        _probe: &mut dyn FnMut() -> (Vec<f32>, usize),
    ) -> Vec<TraceEvent> {
        Vec::new()
    }

    fn phase_a_complete(&mut self, signals: &PhaseSignals) -> bool {
        signals.stable
    }

    fn summary_fields(&self) -> Vec<(String, String)> {
        Vec::new()
    }

    fn describe(&self) -> String {
        "stock Burn — no planner, warm-up ended on step-time stability".into()
    }
}

/// Whether the last two windows of step intervals agree.
///
/// Returns false until there are two full windows, which is what stops a run of
/// three near-identical compilation steps from reading as stable.
fn is_stable(intervals: &[f64]) -> bool {
    let n = intervals.len();
    if n < STABILITY_WINDOW * 2 {
        return false;
    }
    let mean = |xs: &[f64]| xs.iter().sum::<f64>() / xs.len() as f64;
    let last = mean(&intervals[n - STABILITY_WINDOW..]);
    let previous = mean(&intervals[n - 2 * STABILITY_WINDOW..n - STABILITY_WINDOW]);
    previous > 0.0 && ((last - previous).abs() / previous * 100.0) < STABILITY_TOLERANCE_PCT
}

/// Percentile of a sorted slice, by nearest rank.
fn percentile(sorted: &[f64], quantile: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let index = ((quantile * (sorted.len() - 1) as f64).round() as usize).min(sorted.len() - 1);
    sorted[index]
}

/// What a finished run knows about itself.
pub struct RunOutcome {
    pub steps: usize,
    pub phase_a_steps: usize,
    pub phase_a_seconds: f64,
    pub window_steps: usize,
    pub window_seconds: f64,
    pub window_mean_ms: f64,
    pub window_median_ms: f64,
    pub window_band_pct: f64,
    pub first_hundred_ms: f64,
    pub last_hundred_ms: f64,
    /// Whether the two drift slices overlap — true when the window held fewer
    /// than 200 steps, so "first 100" and "last 100" share samples and their
    /// difference understates drift by construction. Measured on a 10-second
    /// MLP window of 80 steps, where both slices were the whole window and the
    /// two figures came out byte-identical, which reads as perfect stability
    /// and means nothing at all.
    pub drift_slices_overlap: bool,
    pub final_loss: Option<f32>,
    pub final_accuracy: Option<f64>,
    /// True when phase A hit its cap rather than its condition. A run this is
    /// set on has a fee that is a lower bound, not a measurement.
    pub phase_a_gave_up: bool,
}

/// Run one training job to its declared length.
pub fn run(
    workload: &mut dyn TrainableWorkload,
    observer: &mut dyn TrainingObserver,
    arguments: &TrainingArguments,
    schedule: &LearningRateSchedule,
    trace: &mut TraceWriter,
) -> Result<RunOutcome, String> {
    let fixed_steps = match arguments.length {
        RunLength::FixedSteps(n) => Some(n),
        RunLength::SettleThenWindow { .. } => None,
    };
    let window_target = match arguments.length {
        RunLength::FixedSteps(_) => 0.0,
        RunLength::SettleThenWindow { window_seconds } => window_seconds,
    };

    trace.write(
        "header",
        &[
            ("architecture", text(arguments.architecture.name())),
            ("dataset", text(arguments.architecture.dataset())),
            ("arm", text(&arguments.arm)),
            ("repeat", count(arguments.repeat)),
            ("smoke", flag(arguments.smoke)),
            ("shape", text(workload.describe())),
            // The EFFECTIVE rate, taken from the schedule that will actually
            // run, never the CLI value. Those were allowed to differ once and
            // the header recorded the number the caller typed while the run
            // used another — a field that lies is worse than a missing one,
            // because anyone grouping traces by it mis-attributes every run.
            ("learning_rate", number(schedule.peak)),
            ("learning_rate_schedule", text(schedule.describe())),
            ("seed", text(format!("{:#x}", arguments.seed))),
            (
                "run_shape",
                text(match arguments.length {
                    RunLength::FixedSteps(n) => format!("fixed {n} steps"),
                    RunLength::SettleThenWindow { window_seconds } => {
                        format!("settle then a {window_seconds:.0} s window")
                    }
                }),
            ),
            // Provenance travels with every number this project produces.
            ("burn", text("0.22.0-pre.2 @ 2c06be35")),
        ],
    );

    observer.before_first_step();

    let started = Instant::now();
    let mut intervals: Vec<f64> = Vec::new();
    let mut window_samples: Vec<f64> = Vec::new();

    let mut in_window = false;
    let mut window_started_at = started;
    let mut phase_a_steps = 0usize;
    let mut phase_a_seconds = 0.0f64;
    let mut phase_a_gave_up = false;
    let mut final_metrics: Option<StepMetrics> = None;

    let mut step = 0usize;
    loop {
        if let Some(limit) = fixed_steps {
            if step >= limit {
                break;
            }
        } else if in_window && window_started_at.elapsed().as_secs_f64() >= window_target {
            break;
        }

        let phase_name = if in_window { "window" } else { "fee" };
        let readback_every = if in_window {
            READBACK_EVERY_INSIDE_WINDOW
        } else {
            READBACK_EVERY_OUTSIDE_WINDOW
        };
        let readback = step.is_multiple_of(readback_every);

        let step_started = Instant::now();
        // The rate is a pure function of the STEP INDEX, never of the run's
        // length. The three arms take different numbers of steps in the same
        // measurement window, so a schedule keyed to run length would apply
        // different rates at the same index — the arms would compute different
        // gradients, their loss trajectories would diverge, and the cross-arm
        // identity check that detects binary drift would be destroyed while
        // presenting as a fusion bug. See `schedule_learning_rate`.
        let metrics = workload.train_step(schedule.rate_at(step), readback);
        workload.sync()?;
        let step_duration = step_started.elapsed().as_secs_f64();

        intervals.push(step_duration);
        if in_window {
            window_samples.push(step_duration * 1e3);
        }
        if metrics.is_some() {
            final_metrics = metrics;
        }

        // Inside the window every step is a line; outside, one in ten. The
        // forecast's uncertainty envelope is the measured wobble, and a
        // summary cannot be un-averaged back into it.
        if in_window || step.is_multiple_of(READBACK_EVERY_OUTSIDE_WINDOW) {
            let mut fields: Vec<(&str, _)> = vec![
                ("step", count(step)),
                ("phase", text(phase_name)),
                ("elapsed_s", number(started.elapsed().as_secs_f64())),
                ("step_ms", number(step_duration * 1e3)),
                ("readback", flag(readback)),
            ];
            if let Some(m) = final_metrics.as_ref().filter(|_| readback) {
                fields.push(("loss", number(m.loss as f64)));
                // The autoencoder has no classes, so it has no accuracy. The
                // field is OMITTED rather than written as zero: a zero accuracy
                // is exactly what a broken classifier produces, and a reader
                // scanning traces should not have to know which architectures
                // are reconstruction objectives to tell the two apart.
                if !arguments.architecture.is_reconstruction() {
                    fields.push(("accuracy", number(m.accuracy())));
                }
                if workload.is_language_model() {
                    fields.push(("bits_per_char", number(m.bits_per_character())));
                }
            }
            trace.write("step", &fields);
        }

        let signals = PhaseSignals {
            step,
            stable: is_stable(&intervals),
        };

        // The probe runs after the step's own sync, so the plan in force is
        // fully applied and no work is in flight. It costs two forward passes
        // once per settle, charged to this run's wall clock like everything
        // else — a correctness check the timing pretends not to have paid for
        // is not an honest number.
        let mut probe = || workload.probe();
        for event in observer.observe(&signals, &mut probe) {
            trace.write(
                "event",
                &[
                    ("step", count(step)),
                    ("elapsed_s", number(started.elapsed().as_secs_f64())),
                    ("label", text(&event.label)),
                    ("detail", text(&event.detail)),
                ],
            );
        }

        if !in_window && fixed_steps.is_none() {
            let capped = step + 1 >= phase_a_max_steps()
                || started.elapsed().as_secs_f64() >= phase_a_max_seconds();
            if observer.phase_a_complete(&signals) || capped {
                phase_a_gave_up = capped && !observer.phase_a_complete(&signals);
                in_window = true;
                phase_a_steps = step + 1;
                phase_a_seconds = started.elapsed().as_secs_f64();
                window_started_at = Instant::now();
                trace.write(
                    "event",
                    &[
                        ("step", count(step)),
                        ("elapsed_s", number(phase_a_seconds)),
                        ("label", text("phase")),
                        (
                            "detail",
                            text(if phase_a_gave_up {
                                "measurement window opened — phase A hit its cap rather than \
                                 its condition, so the fee below is a lower bound"
                            } else {
                                "measurement window opened"
                            }),
                        ),
                    ],
                );
            }
        }

        step += 1;
    }

    let total_steps = step;
    // Wall clock, not the sum of the step durations. They differ by whatever
    // happened between steps — the gather, the upload, the observer's poll —
    // and the forecast divides a real elapsed time by a real step count.
    let window_wall_seconds = if in_window {
        window_started_at.elapsed().as_secs_f64()
    } else {
        0.0
    };
    let mut sorted = window_samples.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

    let mean = |xs: &[f64]| {
        if xs.is_empty() {
            0.0
        } else {
            xs.iter().sum::<f64>() / xs.len() as f64
        }
    };
    let median = if sorted.is_empty() {
        0.0
    } else if sorted.len().is_multiple_of(2) {
        (sorted[sorted.len() / 2 - 1] + sorted[sorted.len() / 2]) / 2.0
    } else {
        sorted[sorted.len() / 2]
    };
    // Half the p5-p95 spread, matching every other noise band in this project.
    // Min/max was tried and rejected: with a few dozen samples the extremes are
    // unstable, and it once reported +-8.5% on a run whose interquartile spread
    // was 1.5%.
    let band = if median > 0.0 {
        (percentile(&sorted, 0.95) - percentile(&sorted, 0.05)) / 2.0 / median * 100.0
    } else {
        0.0
    };
    let head = mean(&window_samples[..window_samples.len().min(100)]);
    let tail = mean(&window_samples[window_samples.len().saturating_sub(100)..]);
    let drift_slices_overlap = window_samples.len() < 200;

    let outcome = RunOutcome {
        steps: total_steps,
        phase_a_steps,
        phase_a_seconds,
        window_steps: window_samples.len(),
        window_seconds: window_wall_seconds,
        window_mean_ms: mean(&window_samples),
        window_median_ms: median,
        window_band_pct: band,
        first_hundred_ms: head,
        last_hundred_ms: tail,
        drift_slices_overlap,
        final_loss: final_metrics.as_ref().map(|m| m.loss),
        final_accuracy: final_metrics.as_ref().map(|m| m.accuracy()),
        phase_a_gave_up,
    };

    let mut summary: Vec<(&str, _)> = vec![
        ("architecture", text(arguments.architecture.name())),
        ("arm", text(&arguments.arm)),
        ("repeat", count(arguments.repeat)),
        ("smoke", flag(arguments.smoke)),
        // The realised shape, on the summary line as well as the header, so a
        // single grep of summaries can never be ambiguous about which cell a
        // number belongs to. Sourced from the workload rather than from the
        // arguments: it reports what was built, clamps included.
        ("shape", text(workload.describe())),
        ("steps", count(outcome.steps)),
        ("total_s", number(started.elapsed().as_secs_f64())),
        ("warmup_steps", count(outcome.phase_a_steps)),
        ("fee_seconds", number(outcome.phase_a_seconds)),
        ("fee_is_lower_bound", flag(outcome.phase_a_gave_up)),
        ("window_steps", count(outcome.window_steps)),
        ("window_seconds", number(outcome.window_seconds)),
        ("window_mean_ms", number(outcome.window_mean_ms)),
        ("window_median_ms", number(outcome.window_median_ms)),
        ("window_band_pct", number(outcome.window_band_pct)),
        ("first_100_mean_ms", number(outcome.first_hundred_ms)),
        ("last_100_mean_ms", number(outcome.last_hundred_ms)),
        ("drift_slices_overlap", flag(outcome.drift_slices_overlap)),
    ];
    if let Some(loss) = outcome.final_loss {
        summary.push(("final_loss", number(loss as f64)));
    }
    if let Some(accuracy) = outcome
        .final_accuracy
        .filter(|_| !arguments.architecture.is_reconstruction())
    {
        summary.push(("final_accuracy", number(accuracy)));
    }
    let shape_fields = workload.shape_fields();
    for (key, value) in &shape_fields {
        summary.push((key.as_str(), text(value)));
    }
    // Arm-specific fields last, so the common schema is stable across arms and
    // a reader can rely on the leading columns being present everywhere.
    let arm_fields = observer.summary_fields();
    for (key, value) in &arm_fields {
        summary.push((key.as_str(), text(value)));
    }
    trace.write("summary", &summary);
    trace.finish();

    Ok(outcome)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stability_needs_two_full_windows_before_it_can_say_anything() {
        // A run of identical early steps must not read as warm: compilation
        // steps are identical to each other and nothing like the settled rate.
        let identical = vec![0.01; STABILITY_WINDOW * 2 - 1];
        assert!(!is_stable(&identical));
        let identical = vec![0.01; STABILITY_WINDOW * 2];
        assert!(is_stable(&identical));
    }

    #[test]
    fn a_falling_step_time_is_not_stable_until_it_stops_falling() {
        // The real warm-up shape: the first steps pay compilation and autotune,
        // and the rate then drops toward its settled value.
        let mut warming: Vec<f64> = (0..STABILITY_WINDOW).map(|_| 0.10).collect();
        warming.extend((0..STABILITY_WINDOW).map(|_| 0.02));
        assert!(
            !is_stable(&warming),
            "a 5x drop between windows read as stable"
        );

        let mut settled = warming.clone();
        settled.extend((0..STABILITY_WINDOW).map(|_| 0.0205));
        assert!(is_stable(&settled));
    }

    #[test]
    fn a_zero_previous_window_cannot_divide_by_zero() {
        // Degenerate but reachable if a clock ever returns zero-length steps.
        let mut intervals = vec![0.0; STABILITY_WINDOW];
        intervals.extend(vec![0.01; STABILITY_WINDOW]);
        assert!(!is_stable(&intervals));
    }

    #[test]
    fn percentiles_of_an_empty_or_single_sample_do_not_panic() {
        assert_eq!(percentile(&[], 0.95), 0.0);
        assert_eq!(percentile(&[4.0], 0.05), 4.0);
        assert_eq!(percentile(&[4.0], 0.95), 4.0);
    }

    #[test]
    fn the_band_is_half_the_p5_to_p95_spread() {
        let sorted: Vec<f64> = (1..=101).map(|i| i as f64).collect();
        // p5 of 101 points is index 5 (value 6), p95 is index 95 (value 96).
        assert_eq!(percentile(&sorted, 0.05), 6.0);
        assert_eq!(percentile(&sorted, 0.95), 96.0);
    }
}
