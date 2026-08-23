//! blaze-core — the adaptive fusion planner.
//!
//! Burn decides how to group tensor operations into GPU kernels with a fixed
//! policy: merge everything that legally can be merged. That policy is not a
//! choice, and measurement shows it is sometimes wrong — by 19% against simply
//! not fusing on an MLP at width 1025, and by 4.2% against an *intermediate*
//! partition on an attention stack.
//!
//! This crate replaces the assumption with a measurement. Given a workload it
//! enumerates the legal partitions, proves each one is genuinely different,
//! checks each computes the same answer, times the survivors, and picks the
//! fastest one that clears the measurement noise.
//!
//! # The pipeline, and why it is in this order
//!
//! ```text
//!   enumerate      every legal clustering, from instrumented cut points
//!       │
//!       ▼
//!   confirm        POSITIVE proof each candidate genuinely differs
//!       │          ← before timing, never after
//!       ▼
//!   verify         fingerprint EVERY candidate; reject any that changes
//!       │          the answer, however fast it is
//!       ▼
//!   measure        time only the verified survivors, interleaved
//!       │
//!       ▼
//!   select         fastest that beats the baseline by more than the band
//!       │
//!       ▼
//!   guard          record the conditions this answer depends on
//! ```
//!
//! **Confirm comes before measure, and that ordering is not stylistic.** This
//! project has produced three separate controls that ran clean while changing
//! nothing: a stride-based veto that reported five distinct plans with
//! fused-block counts of 262/264/264/264/264, a `max_blocks = 1` setting that
//! produced a byte-identical partition to the default, and an in-process mask
//! flip that timed two plans that were secretly the same plan. Every one
//! produced a plausible number rather than an error. Timing two identical
//! things and reporting the difference is the defining failure mode of this
//! work, so the core refuses to time anything it has not first proven different.
//!
//! **Verify covers every candidate, not just the winner.** One extra forward
//! pass each is negligible beside the timing samples, and it means a
//! numerically broken plan can never win on speed and be discovered later.

pub mod confirm_plan_changed;
pub mod describe_plan_outcome;
pub mod enumerate_partition_space;
pub mod guard;
pub mod measure_candidate_plans;
pub mod select_winning_plan;
pub mod summarise_timing_samples;
pub mod track_selection_drift;
pub mod verify_plan_equivalence;

use std::time::Duration;

pub use confirm_plan_changed::PlanSignature;
pub use enumerate_partition_space::{Candidate, CandidateKind, CutPoint};
pub use guard::ValidityContract;
pub use select_winning_plan::{CandidateOutcome, RejectReason, SelectionReport};
pub use summarise_timing_samples::TimingSamples;
pub use verify_plan_equivalence::{EquivalenceVerdict, OutputFingerprint};

/// Everything the planner needs from the world it is planning for.
///
/// The caller owns the framework, the device and the model; the core owns the
/// decisions. Splitting it here is what keeps this crate dependency-free and
/// unit-testable against a fake runner with no GPU present.
pub trait WorkloadRunner {
    /// Make the given candidate the plan that subsequent runs will use.
    ///
    /// For the Burn adapter this sets the veto mask and bumps the plan
    /// generation. The generation bump is the load-bearing half: Burn explores
    /// a graph once and serves the cached plan forever, so setting a mask
    /// without invalidating the cache changes nothing while appearing to work.
    fn apply(&mut self, candidate: &Candidate);

    /// Execute the workload once, without waiting for the device.
    fn run_once(&mut self);

    /// Block until the device has genuinely finished all outstanding work.
    ///
    /// Must flush any host-side queue *and* wait for the device. Burn's fusion
    /// backend buffers operations in order to build its optimisations, and GPU
    /// execution is asynchronous on top of that, so a timer closed without both
    /// measures how fast the host can enqueue work — about a thousand times
    /// faster than the work, and meaningless.
    fn sync(&mut self);

    /// Report what plan actually ran, for the confirm step.
    ///
    /// This is the positive evidence that a candidate is genuinely different.
    /// It must reflect observed execution — fused block counts, the accepted
    /// merge set — never the candidate that was requested.
    fn observe_plan(&mut self) -> PlanSignature;

    /// Fingerprint the workload's current output, for the verify step.
    fn fingerprint(&mut self) -> OutputFingerprint;

    /// The cut points this workload actually exposes, discovered by
    /// instrumenting a baseline run rather than assumed.
    fn discover_cut_points(&mut self) -> Vec<CutPoint>;

    /// Describe the workload, for the report.
    fn describe(&self) -> String;
}

/// How hard to work at selection. Separated from the runner so the same
/// planner serves a quick interactive run and a publication-grade sweep.
#[derive(Debug, Clone)]
pub struct SelectionBudget {
    /// Iterations discarded before any sample is kept, per candidate.
    pub warmup: usize,
    /// Timed samples per candidate, per round.
    pub samples: usize,
    /// Interleaved rounds. More rounds beat more samples: rounds spread
    /// thermal drift across candidates, samples only average within one
    /// thermal state.
    pub rounds: usize,
    /// Relative tolerance for the equivalence check. Fusion legitimately
    /// changes rounding — a value kept in a register avoids a round trip
    /// through memory — so byte equality is the wrong bar and would reject
    /// correct plans. Predictions are always compared exactly regardless.
    pub equivalence_rtol: f64,
}

impl Default for SelectionBudget {
    fn default() -> Self {
        Self {
            warmup: 12,
            samples: 15,
            rounds: 3,
            equivalence_rtol: 1e-4,
        }
    }
}

impl SelectionBudget {
    /// A cheap budget for a live training run, where selection iterations are
    /// real training steps and the cost is only the penalty of running some of
    /// them under a suboptimal plan.
    pub fn runtime() -> Self {
        Self {
            warmup: 3,
            samples: 8,
            rounds: 2,
            equivalence_rtol: 1e-4,
        }
    }

    /// Total workload executions this budget implies, per candidate.
    pub fn iterations_per_candidate(&self) -> usize {
        (self.warmup + self.samples) * self.rounds
    }
}

/// Run the whole pipeline and return everything it learned.
///
/// The report is deliberately exhaustive rather than just naming a winner:
/// rejected candidates carry their reason, and confirmed-identical candidates
/// are reported as such. A planner that silently drops what it discarded is a
/// planner nobody can debug.
pub fn select_best_plan<R: WorkloadRunner>(
    runner: &mut R,
    budget: &SelectionBudget,
) -> SelectionReport {
    let started = std::time::Instant::now();

    let cut_points = runner.discover_cut_points();
    let candidates = enumerate_partition_space::enumerate(&cut_points);

    let confirmed = confirm_plan_changed::confirm_all(runner, &candidates);
    let verified = verify_plan_equivalence::verify_all(runner, confirmed, budget.equivalence_rtol);
    let timed = measure_candidate_plans::measure_all(runner, &verified, budget);

    let mut report = select_winning_plan::select(timed, started.elapsed());
    // Whether the space was exhausted or sampled changes what a negative result
    // means, so it is carried rather than inferred by the reader.
    report.exhaustive = enumerate_partition_space::was_exhaustive(&cut_points);
    report.cut_points = cut_points;
    report.workload = runner.describe();
    report.selection_cost = started.elapsed();
    report
}

/// How long training must run for selection to have paid for itself.
///
/// Returns `None` when the winner is not faster than the baseline, because
/// there is then no saving to amortise and any number would be a fiction.
///
/// The naive form of this — selection cost divided by the per-run saving —
/// overstates the cost during training, where the selection iterations are
/// themselves real training steps doing real work. The true cost there is only
/// the penalty of running some steps under a suboptimal plan, which is roughly
/// an order of magnitude smaller. Both are reported so the distinction is
/// visible rather than assumed.
pub fn break_even(selection_cost: Duration, baseline_ms: f64, winner_ms: f64) -> Option<Duration> {
    let saving_fraction = (baseline_ms - winner_ms) / baseline_ms;
    if saving_fraction <= 0.0 {
        return None;
    }
    Some(Duration::from_secs_f64(
        selection_cost.as_secs_f64() / saving_fraction,
    ))
}
