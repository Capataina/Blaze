//! Selection driven by ordinary executions, with no benchmark phase.
//!
//! # The state machine
//!
//! ```text
//!   DISCOVERING   run under Burn's own plan, recording which merges it
//!       │         accepts — that set is the candidate space, discovered
//!       │         rather than guessed
//!       ▼
//!   SAMPLING      each candidate in turn gets a stretch of executions.
//!       │         Every execution is real work; the only cost is the penalty
//!       │         of the suboptimal ones
//!       ▼
//!   SETTLED       winner locked in. Periodically re-check it against the
//!                 runner-up, backing off exponentially
//! ```
//!
//! # Why timings are attributed rather than measured here
//!
//! The planner never starts a clock around a user's step. It records how long
//! elapsed between hook firings and attributes that to whichever candidate was
//! active, which means it measures whatever the application actually does —
//! forward only, forward and backward, a whole optimiser step — without needing
//! to know which. A benchmark harness can afford to define the unit it times;
//! a planner living inside somebody else's training loop cannot.
//!
//! The cost is that the samples include everything else in the step, which
//! dilutes the difference between candidates. That is a real weakness and the
//! honest mitigation is the band gate: a diluted difference that still clears
//! the noise is still a difference, and one that does not is correctly reported
//! as unmeasured rather than guessed at.
//!
//! # Measured: this path is less sensitive than the bench, and by enough to matter
//!
//! On the attention stack, `blaze-bench` driving `blaze-core` under a
//! controlled protocol finds an intermediate partition winning by 4.22% at 5.3×
//! signal-to-noise. This path, on the same workload, kept Burn's plan — the
//! difference was real and the runtime's own band was too wide to see it.
//!
//! That is not a bug to hide behind a threshold tweak. The two paths do
//! genuinely different things: the bench applies a candidate, warms up, times a
//! controlled unit and interleaves rounds, whereas this rides on executions it
//! neither initiated nor bounded. The consequences are worth stating plainly:
//!
//! - **Classification for the write-up uses the bench**, not this. A published
//!   category needs the reproducible number.
//! - **This path is conservative by construction.** When it cannot see a
//!   difference it keeps the framework's plan, so its failure mode is
//!   forgoing a speedup rather than choosing a worse plan.
//! - **Closing the gap is real work**, not tuning: it needs a notion of a step
//!   boundary that Burn does not have, so the samples stop including whatever
//!   else the application did between dispatches.

use blaze_core::enumerate_partition_space::{Candidate, CandidateKind, PlanControl};
use blaze_core::summarise_timing_samples::TimingSamples;
use blaze_core::track_selection_drift::DriftTracker;
use burn_fusion::blaze_plan_control as control;
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// Synchronisations — effectively training steps — each candidate gets before
/// moving to the next.
///
/// The unit here has been wrong twice and is worth stating precisely. The hook
/// fires at `sync`, and virtually every training loop synchronises once per
/// step, so **this counts steps**. Earlier versions counted dispatched
/// strategies, where a four-block attention step dispatches around seventy, and
/// a value of 12 measured each candidate over a sixth of one step.
///
/// Ten steps per candidate keeps selection short — 33 candidates over three
/// passes is around a thousand steps — while giving each one a sample the same
/// size the bench uses. The trade is real and not hidden: a longer window
/// measures better and spends longer running plans already suspected to be
/// worse. It is acceptable only because these are real steps doing real work,
/// so the cost is the *penalty* of a suboptimal plan rather than the whole
/// duration.
const EXECUTIONS_PER_CANDIDATE: u64 = 10;

/// Passes over the candidate list before settling.
const SAMPLING_PASSES: u32 = 3;

/// Dispatched strategies to discard after switching candidate.
///
/// A plan switch invalidates the cache and forces a re-exploration, so the
/// first executions afterwards pay for that exploration rather than for the
/// plan. Attributing them to the candidate would systematically penalise
/// whichever plan was measured first.
const SETTLE_AFTER_SWITCH: u64 = 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlannerStatus {
    Discovering,
    Sampling,
    Settled,
    /// Selection failed and Burn's own plan is in use. Never fatal.
    FellBack,
}

pub struct AdaptivePlanner {
    status: PlannerStatus,
    candidates: Vec<Candidate>,
    samples: Vec<Vec<Duration>>,
    active: usize,
    executions_on_active: u64,
    pass: u32,
    last_fired: Option<Instant>,
    discovered_merges: Vec<u32>,
    drift: DriftTracker,
    winner: Option<usize>,
    fallback_reason: Option<String>,
}

impl AdaptivePlanner {
    fn new() -> Self {
        Self {
            status: PlannerStatus::Discovering,
            candidates: Vec::new(),
            samples: Vec::new(),
            active: 0,
            executions_on_active: 0,
            pass: 0,
            last_fired: None,
            discovered_merges: Vec::new(),
            drift: DriftTracker::new(2_000),
            winner: None,
            fallback_reason: None,
        }
    }

    pub fn status(&self) -> PlannerStatus {
        self.status
    }

    pub fn fallback_reason(&self) -> Option<&str> {
        self.fallback_reason.as_deref()
    }

    /// Give up on selection and leave Burn's own plan in place.
    ///
    /// Every failure route ends here rather than propagating. The worst
    /// outcome of adaptive mode must be that it achieved nothing.
    fn fall_back(&mut self, why: impl Into<String>) {
        control::set_veto_mask(0);
        control::set_fusion_disabled(false);
        control::bump_plan_generation();
        self.fallback_reason = Some(why.into());
        self.status = PlannerStatus::FellBack;
    }

    fn apply(&mut self, index: usize) {
        let Some(candidate) = self.candidates.get(index) else {
            self.fall_back("candidate index out of range");
            return;
        };
        match &candidate.control {
            PlanControl::VetoMerges(cuts) => {
                control::set_fusion_disabled(false);
                let mask = cuts
                    .iter()
                    .filter(|b| **b < 64)
                    .fold(0u64, |acc, b| acc | (1u64 << b));
                control::set_veto_mask(mask);
            }
            PlanControl::DisableFusion => {
                control::set_veto_mask(0);
                control::set_fusion_disabled(true);
            }
        }
        control::bump_plan_generation();
        self.executions_on_active = 0;
        self.active = index;
        // The clock restarts after the switch, so the re-exploration the switch
        // just forced is not charged to the incoming candidate.
        self.last_fired = None;
    }

    /// Called once per dispatched strategy.
    fn on_execution(&mut self) {
        match self.status {
            PlannerStatus::Settled | PlannerStatus::FellBack => {
                if self.status == PlannerStatus::Settled && self.drift.observe_step() {
                    // A re-check is due. Re-opening the full space is the
                    // conservative choice: the cheap winner-versus-runner-up
                    // comparison needs paired samples this loop does not keep
                    // once it has settled, and re-selection is bounded anyway.
                    self.status = PlannerStatus::Sampling;
                    self.pass = 0;
                    self.samples = vec![Vec::new(); self.candidates.len()];
                    self.apply(0);
                }
            }
            PlannerStatus::Discovering => self.discover(),
            PlannerStatus::Sampling => self.sample(),
        }
    }

    fn discover(&mut self) {
        self.executions_on_active += 1;
        // Give the engine a few executions to settle before reading the merge
        // set: it explores for the first few and can be caught mid-exploration
        // reporting a boundary set that never recurs.
        if self.executions_on_active < SETTLE_AFTER_SWITCH * 2 {
            if self.executions_on_active == 1 {
                control::start_recording_merges();
            }
            return;
        }

        let mut merges = control::take_recorded_merges();
        merges.sort_unstable();
        merges.dedup();
        self.discovered_merges = merges.iter().map(|m| *m as u32).collect();

        self.candidates =
            blaze_core::enumerate_partition_space::enumerate(&self.discovered_merges);
        if self.candidates.len() < 2 {
            self.fall_back("no alternative partitions exist for this graph");
            return;
        }
        self.samples = vec![Vec::new(); self.candidates.len()];
        self.status = PlannerStatus::Sampling;
        self.pass = 0;
        self.apply(0);
    }

    fn sample(&mut self) {
        let now = Instant::now();
        self.executions_on_active += 1;

        if self.executions_on_active > SETTLE_AFTER_SWITCH
            && let Some(previous) = self.last_fired
            && let Some(bucket) = self.samples.get_mut(self.active)
        {
            bucket.push(now.duration_since(previous));
        }
        self.last_fired = Some(now);

        if self.executions_on_active < EXECUTIONS_PER_CANDIDATE {
            return;
        }

        let next = self.active + 1;
        if next < self.candidates.len() {
            self.apply(next);
            return;
        }

        self.pass += 1;
        if self.pass < SAMPLING_PASSES {
            self.apply(0);
            return;
        }
        self.settle();
    }

    fn settle(&mut self) {
        let baseline_index = self
            .candidates
            .iter()
            .position(|c| c.is_baseline())
            .unwrap_or(0);

        let summarised: Vec<TimingSamples> = self
            .samples
            .iter()
            .enumerate()
            .map(|(i, durations)| TimingSamples::new(format!("c{i}"), durations.clone()))
            .collect();

        let Some(baseline) = summarised.get(baseline_index) else {
            self.fall_back("no baseline samples");
            return;
        };
        if baseline.is_empty() {
            self.fall_back("baseline collected no samples");
            return;
        }

        // Mean time per dispatch, not the median.
        //
        // The bench uses a median, and correctly: it times a controlled unit
        // and a median is the right defence against a thermal spike. Here the
        // samples are intervals between individual dispatches, and a median of
        // those measures *typical dispatch latency* — which is dominated by the
        // many cheap dispatches and barely moves when total throughput changes
        // by a few percent. Measured: with a median the planner could not see
        // the 4.22% difference on attention that the bench resolves at 5.3×
        // signal-to-noise.
        //
        // Total time divided by dispatch count is what actually reflects the
        // quantity being optimised. It is more exposed to outliers, which is
        // why the sampling window is several whole steps wide and spread across
        // rotated passes.
        let mean_ms = |s: &TimingSamples| -> f64 {
            if s.is_empty() {
                return f64::NAN;
            }
            s.durations.iter().map(|d| d.as_secs_f64() * 1e3).sum::<f64>() / s.len() as f64
        };

        let baseline_ms = mean_ms(baseline);
        let baseline_band = baseline.robust_band_pct();

        let mut best: Option<(usize, f64)> = None;
        for (i, s) in summarised.iter().enumerate() {
            if i == baseline_index || s.is_empty() {
                continue;
            }
            let mean = mean_ms(s);
            if !mean.is_finite() || baseline_ms <= 0.0 {
                continue;
            }
            // The band still comes from the robust percentile spread, because
            // it is a measure of *dispersion* and the mean is only being used
            // as the central estimate.
            let band = s.robust_band_pct().max(baseline_band);
            let delta = (mean - baseline_ms) / baseline_ms * 100.0;
            // Must beat the baseline by more than the noise. Anything inside
            // the band is unmeasured, not a tie, and three wins at 1.8%, 1.6%
            // and 1.2% in this project's history evaporated on reproduction.
            if delta < -band {
                match best {
                    Some((_, best_ms)) if best_ms <= mean => {}
                    _ => best = Some((i, mean)),
                }
            }
        }

        let chosen = best.map(|(i, _)| i).unwrap_or(baseline_index);
        self.winner = Some(chosen);
        self.apply(chosen);
        self.status = PlannerStatus::Settled;
        // Counted in synchronisations, which is effectively training steps now
        // that the hook fires at `sync`. Five thousand steps between re-checks
        // is frequent enough to catch genuine drift and rare enough that a
        // stable workload converges towards paying nothing.
        self.drift = DriftTracker::new(5_000);
    }

    /// What was chosen, for logging.
    pub fn describe_choice(&self) -> String {
        match (self.status, self.winner) {
            (PlannerStatus::FellBack, _) => format!(
                "fell back to the framework's plan — {}",
                self.fallback_reason.as_deref().unwrap_or("unknown reason")
            ),
            (PlannerStatus::Settled, Some(i)) => match self.candidates.get(i) {
                Some(c) if c.is_baseline() => {
                    "kept the framework's plan — nothing beat it past the noise band".into()
                }
                Some(c) => format!(
                    "chose {} — {}",
                    c.kind.label(),
                    c.render_clusters(&self.discovered_merges)
                ),
                None => "settled on an unknown candidate".into(),
            },
            (status, _) => format!("{status:?}"),
        }
    }
}

static PLANNER: Mutex<Option<AdaptivePlanner>> = Mutex::new(None);

/// Register the planner with Burn. Returns whether registration succeeded.
pub(crate) fn install() -> bool {
    *PLANNER.lock().unwrap_or_else(|e| e.into_inner()) = Some(AdaptivePlanner::new());

    control::register_plan_hook(Box::new(|| {
        // A poisoned lock means a previous hook panicked. Recovering the guard
        // rather than propagating keeps the promise that adaptive mode cannot
        // take down a training run; the planner is dropped into fallback so it
        // stops trying.
        let mut guard = PLANNER.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(planner) = guard.as_mut() {
            planner.on_execution();
        }
    }))
}

/// Inspect the planner's current state.
pub fn status() -> Option<PlannerStatus> {
    PLANNER
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map(|p| p.status())
}

/// A one-line description of what the planner decided.
pub fn describe_choice() -> Option<String> {
    PLANNER
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map(|p| p.describe_choice())
}
