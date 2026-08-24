//! Selection driven by ordinary executions, with no benchmark phase.
//!
//! # The state machine
//!
//! ```text
//!   DISCOVERING   run under Burn's own plan, recording which merges it
//!       │         accepts — that set is the candidate space, discovered
//!       │         rather than guessed
//!       ▼
//!   SAMPLING      a short pilot rotation first — successive halving drops any
//!       │         candidate far behind the running best, so a catastrophic
//!       │         plan costs a few steps rather than a full window. Survivors
//!       │         then each get full stretches of executions. Every execution
//!       │         is real work; the only cost is the penalty of the
//!       │         suboptimal ones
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
//! # The sensitivity gap: diagnosed as six defects, each fixed on evidence
//!
//! For its first weeks this path could not see the 4.22% intermediate win the
//! bench resolves on attention at 5.3× signal-to-noise — it kept Burn's plan
//! every time. That was blamed on the path's nature (riding on executions it
//! does not control). The real causes were six specific defects here, found
//! 2026-08-24, each leaving a measured fingerprint:
//!
//! - **Discovery was armed too late.** The merge recorder started on the
//!   first hook firing — but the hook fires at sync, after step 1, and Burn's
//!   main exploration (where nearly every merge is accepted) happens *during*
//!   step 1. A 4-step window caught boundaries {2,3} of 8; the planner raced
//!   a 2-candidate space that never contained the winner. The recorder is now
//!   armed in `install()`, before any execution, and records through warm-up.
//! - **The pilot compared cold candidates against warm ones.** Sampling from
//!   step ~3 charges kernel compilation and autotune to whichever candidates
//!   rotate first; the 50% cull read that inflation as "hopeless" and killed
//!   most of a space including the known winner (settled at step 73 where the
//!   pilot alone needed 165). The `Warming` state now delays all comparison
//!   until two consecutive 8-step windows agree within 10%.
//! - **The gate judged means by raw-sample spread.** The decision compares
//!   means of ~30 intervals, whose uncertainty is the standard error — √n
//!   tighter than the per-step p5–p95 band the old gate demanded a win beat.
//!   A 4.2% real difference died against a band it could never clear while
//!   the mean it moved was resolvable all along. The gate is now 3× the
//!   standard error of the difference plus a majority-of-passes check.
//! - **Exhaustive enumeration is exponential.** Full-window discovery found 8
//!   boundaries → 2⁸ candidates → thousands of selection steps that never
//!   finished. The planner now always runs greedy forward selection: linear
//!   per round, winner seeds the next round. The exhaustive space stays the
//!   bench's, where ground truth is the job and offline time is cheap.
//! - **Selection waited for evidence it already held.** Fixing discovery
//!   widened the space, and the MLP's 19% winner then had to sit through every
//!   pass of it — a 400-step run ended before selection did. A decision check
//!   now runs at every pass boundary under the classic sequential-testing
//!   guard: an early look pays 5σ and unanimity where the final look pays 3σ
//!   and majority. A 19% effect proves itself in one pass; a 4% effect fails
//!   the early bar and correctly keeps sampling. Settling on the MLP moved
//!   from step 511 to step 121, same winner.
//! - **Exhaustive enumeration then left the runtime entirely.** Restricting it
//!   to small spaces was not enough: at five boundaries exhaustive costs 33
//!   candidates where rounds cost seven, and at zero or one boundary the two
//!   construct identical sets, so it bought nothing at any size this path
//!   meets.
//!
//! With all six landed, this path chose an intermediate partition on
//! attention for the first time — 76.7 s vs stock-full's 78.5 s at N=1800,
//! full selection cost included, same winner across two runs.
//!
//! What stays true: **classification for the write-up uses the bench**, whose
//! controlled protocol and exhaustive space remain the reproducible ground
//! truth, and this path stays conservative — when it cannot prove a
//! difference it keeps the framework's plan.
//!
//! # The equivalence gate, and why the caller supplies the probe
//!
//! Speed alone never settles anything here. A plan that changes the answer is
//! rejected however fast it is, which is the same hard gate the bench applies
//! to every candidate it times.
//!
//! The planner cannot run that check by itself, and the reason is structural
//! rather than incidental: it lives in a sync hook and has no model, no
//! tensors and no idea what this application's output even is. So the check is
//! inverted — the caller hands in a **probe**, a closure that runs one forward
//! pass and returns an [`OutputFingerprint`], and
//! [`verify_settled_choice`] drives it twice: once under the winner, once
//! under the framework's own plan. Two fingerprints, compared by
//! `blaze-core`, whose doctrine is unchanged — summary statistics get a
//! relative tolerance, predictions are compared exactly, non-finite means
//! broken rather than different.
//!
//! Verification runs on the application's thread and never from inside the
//! hook, which two things make necessary. A probe is free to synchronise, and
//! a sync fires the hook, so a probe called from within the hook would recurse
//! through Burn's re-entrancy guard into a planner mid-decision. And the hook
//! takes the planner's lock, which is not reentrant, so the lock is released
//! around every probe call — holding it would hang the training loop, the one
//! outcome this crate promises cannot happen.
//!
//! While a probe runs, the planner is a complete no-op: no sample is
//! attributed, no drift is counted, no state moves. The probe's own executions
//! are not the application's work and must not be mistaken for it, and the
//! interval clock is reset afterwards so the next real step is not charged for
//! the pause.
//!
//! **A probe is optional and its absence is reported, never assumed away.** An
//! application that supplies none still gets adaptive selection; it is told,
//! in [`describe_choice`], that the choice is unverified. A check that did not
//! run is not a check that passed.

use blaze_core::enumerate_partition_space::{enumerate_forward_round, Candidate, PlanControl};
use blaze_core::track_selection_drift::DriftTracker;
use blaze_core::{EquivalenceVerdict, OutputFingerprint, SelectionBudget};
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

/// Full passes over the surviving candidates before settling. A pilot pass
/// runs before these — see [`PILOT_EXECUTIONS`].
const SAMPLING_PASSES: u32 = 3;

/// Steps each candidate gets in the pilot pass — the successive-halving stage.
///
/// Selection cost is a property of the worst candidate, not of the workload.
/// Measured on the elementwise chain: the unfused endpoint runs 12× slower
/// than fused (41 ms vs 3.4 ms per step), and giving it the same 30-step
/// window as everything else cost 1.23 s of a 1.30 s total gap against stock.
/// The pilot ends that: every candidate gets a few steps, anything already
/// hopeless is dropped, and only survivors get the full windows.
///
/// Two settle steps are discarded after the switch, so this yields three
/// usable samples — enough to resolve a 12× gap, nowhere near enough to
/// resolve a 2% one, which is exactly the division of labour intended.
const PILOT_EXECUTIONS: u64 = SETTLE_AFTER_SWITCH + 3;

/// How far behind the running best a candidate must be, in percent, before
/// the pilot drops it.
///
/// Deliberately enormous. Three candidate "wins" at 1.81%, 1.55% and 1.20%
/// in this project's history evaporated on reproduction, so a drop rule
/// anywhere near single digits risks the symmetric error — killing a real
/// winner for being slightly behind on three noisy samples. Nothing worth
/// keeping is 50% behind the best; the chain's dud is 1100% behind.
const DROP_IF_BEHIND_PCT: f64 = 50.0;

/// A candidate wins outright when its advantage exceeds this many standard
/// errors of the mean difference. Three, not two, because every selection
/// tests up to 2ⁿ candidates against the baseline at once — at looser
/// thresholds a phantom winner per run is a statistical guarantee.
const DECIDE_SIGMA: f64 = 3.0;

/// Above one standard error but below [`DECIDE_SIGMA`], a candidate is
/// suggestive rather than proven, and earns the finalist round: everyone else
/// is dropped and sampling continues on just it and the baseline, so the
/// marginal case is resolved by more data rather than guessed either way.
const EXPLORE_SIGMA: f64 = 1.0;

/// A candidate this many standard errors ahead at a PASS BOUNDARY ends
/// sampling immediately, without waiting for the remaining passes.
///
/// Sequential testing with the classic guard: an early look pays a stricter
/// threshold than the final one (5σ against 3σ), and must be unanimous
/// across every completed full pass. The case this exists for is measured:
/// the MLP at width 1025 has a 19% winner, and making it wait through every
/// pass of a ten-candidate round meant a 400-step run ended before selection
/// did. A 19% effect proves itself in one pass; a 4% effect fails this bar
/// and correctly continues into the full windows.
const EARLY_DECIDE_SIGMA: f64 = 5.0;

/// Steps per window when judging whether the process has warmed up.
const WARMUP_WINDOW: usize = 8;

/// Two consecutive warm-up windows agreeing within this percentage means the
/// process has stabilised and comparisons may begin.
///
/// The defect this prevents was measured, not imagined: with the pilot
/// starting at step ~3, the first candidates in the rotation were sampled
/// while kernel compilation and autotune were still running — their pilot
/// means were inflated by cold-start cost, the 50% cutoff read that inflation
/// as "hopeless candidate", and on attention the cull removed most of a
/// 33-candidate space including the known winner. Selection settled at step
/// 73 on a space whose pilot alone should take 165 steps, and kept the
/// framework's plan. Candidates must be compared under the same conditions,
/// and the first ~100 steps of a process are not the same conditions.
const WARMUP_TOLERANCE_PCT: f64 = 10.0;

/// Give up waiting for stability after this many warm-up steps and proceed.
/// A workload whose step time never stabilises will produce noisy selection
/// either way; stalling forever is the only unacceptable outcome.
const WARMUP_MAX_STEPS: usize = 300;

/// Dispatched strategies to discard after switching candidate.
///
/// A plan switch invalidates the cache and forces a re-exploration, so the
/// first executions afterwards pay for that exploration rather than for the
/// plan. Attributing them to the candidate would systematically penalise
/// whichever plan was measured first.
const SETTLE_AFTER_SWITCH: u64 = 2;

/// Relative tolerance for the live equivalence gate.
///
/// Read from the core's own runtime budget rather than restated as a literal,
/// so the live path and the bench cannot drift apart on what counts as
/// rounding — one number, one owner. It governs the summary statistics only;
/// predictions are compared exactly whatever it is.
fn equivalence_rtol() -> f64 {
    SelectionBudget::runtime().equivalence_rtol
}

/// What is known about the numerical standing of the settled choice.
///
/// Three states rather than a `bool`, because "not checked" and "checked and
/// fine" are the two that get conflated, and conflating them is how a report
/// comes to imply a verification that never ran.
#[derive(Debug, Clone, PartialEq)]
pub enum EquivalenceState {
    /// Settled on a plan of our own choosing that no probe has judged.
    Unverified,
    /// Settled on the framework's own plan. Vacuously equivalent: there is no
    /// second computation for it to disagree with, so this is recorded as
    /// *nothing to verify* rather than as a passed check.
    Vacuous,
    /// A probe compared the winner against the framework's plan.
    Judged {
        verdict: EquivalenceVerdict,
        /// Whether the two probes were *observed* to execute differently.
        ///
        /// Carried beside the verdict rather than assumed, because an
        /// agreeing comparison of two identical plans is the failure mode
        /// this project has hit three times — the stride veto, `max_blocks =
        /// 1`, and the in-process mask flip each ran clean while changing
        /// nothing. A verdict without this is consistent with having compared
        /// a plan against itself, which agrees always and proves nothing.
        plans_observed_distinct: bool,
    },
}

/// The result of driving the equivalence gate once.
#[derive(Debug, Clone, PartialEq)]
pub enum VerificationOutcome {
    /// Not settled, already judged, or settled on the framework's own plan.
    NothingToVerify,
    /// The winner computes the same answers and remains in force.
    ///
    /// `plans_observed_distinct` is the honest qualifier: false means the two
    /// probes dispatched identically, so the agreement is consistent with
    /// having compared one plan against itself and proves less than it looks.
    Accepted {
        verdict: EquivalenceVerdict,
        plans_observed_distinct: bool,
    },
    /// The winner changed the answer. It is abandoned permanently and the
    /// framework's plan is back in force.
    Rejected(EquivalenceVerdict),
    /// Verification could not be completed, for the recorded reason. The
    /// framework's plan is in force either way.
    ///
    /// Deliberately distinct from [`VerificationOutcome::Rejected`]: nothing
    /// was proven about the winner's arithmetic, so reporting it as having
    /// changed the answer would be a claim the evidence does not carry.
    Failed(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlannerStatus {
    Discovering,
    /// Waiting for per-step time to stabilise before any comparison starts.
    Warming,
    Sampling,
    Settled,
    /// Selection failed and Burn's own plan is in use. Never fatal.
    FellBack,
}

pub struct AdaptivePlanner {
    status: PlannerStatus,
    candidates: Vec<Candidate>,
    /// Indexed `[candidate][pass]` — the pass grouping is load-bearing, not
    /// bookkeeping. Passes are rotated, so thermal drift is shared *within* a
    /// pass and a per-pass comparison against the baseline cancels it, the
    /// same way the bench's interleaving does.
    samples: Vec<Vec<Vec<Duration>>>,
    /// Candidates the pilot pass eliminated. Parallel to `candidates`.
    dropped: Vec<bool>,
    /// Set once the marginal-case head-to-head has run, so it cannot loop.
    finalist_round: bool,
    /// Step intervals observed while waiting for the process to stabilise.
    warm_intervals: Vec<f64>,
    /// The cut set every candidate in the current greedy round builds on.
    round_base: Vec<u32>,
    active: usize,
    executions_on_active: u64,
    pass: u32,
    last_fired: Option<Instant>,
    discovered_merges: Vec<u32>,
    drift: DriftTracker,
    winner: Option<usize>,
    fallback_reason: Option<String>,
    /// What the equivalence gate knows about the current settled choice.
    /// Reset by every settle, so a drift-triggered re-selection is re-verified
    /// rather than inheriting the previous winner's verdict.
    equivalence: EquivalenceState,
    /// Set while a probe is running. The planner is a complete no-op in this
    /// window: a probe's executions are not the application's work, and
    /// attributing them to whichever candidate is active would charge one
    /// candidate for a measurement that has nothing to do with it.
    verifying: bool,
}

impl AdaptivePlanner {
    fn new() -> Self {
        Self {
            status: PlannerStatus::Discovering,
            candidates: Vec::new(),
            samples: Vec::new(),
            dropped: Vec::new(),
            finalist_round: false,
            warm_intervals: Vec::new(),
            round_base: Vec::new(),
            active: 0,
            executions_on_active: 0,
            pass: 0,
            last_fired: None,
            discovered_merges: Vec::new(),
            drift: DriftTracker::new(2_000),
            winner: None,
            fallback_reason: None,
            equivalence: EquivalenceState::Unverified,
            verifying: false,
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
        // A probe is running, so this firing is ours rather than the
        // application's. Returning here is a *complete* no-op — no sample, no
        // drift observation, no state transition — because every one of those
        // would be evidence manufactured by the measurement itself. The
        // interval clock is reset when the episode ends, so the next real step
        // is not charged for the pause either.
        if self.verifying {
            return;
        }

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
                    // A re-check starts from the full space: the workload may
                    // have shifted in exactly the way that revives a candidate
                    // the pilot once dropped.
                    self.dropped = vec![false; self.candidates.len()];
                    self.finalist_round = false;
                    self.apply(0);
                }
            }
            PlannerStatus::Discovering => {
                // One transition step to seed the interval clock. The merge
                // recorder is NOT armed here: the hook fires at sync, after
                // step 1 has already executed, and Burn performs its main
                // exploration — where nearly every merge is accepted — during
                // step 1. Arming on the first firing starts the recording
                // just after the interesting part ended; measured on
                // attention, it caught boundaries {2,3} of {1..6} and the
                // planner raced a 2-candidate space while the real winner's
                // cuts were never enumerated. The recorder is armed in
                // `install()` instead, before any execution exists, and the
                // whole warming period extends the observation window.
                self.last_fired = Some(Instant::now());
                self.status = PlannerStatus::Warming;
            }
            PlannerStatus::Warming => self.warm(),
            PlannerStatus::Sampling => self.sample(),
        }
    }

    /// Run under the framework's own plan until per-step time stabilises.
    ///
    /// No veto is applied and no comparison happens here — the whole point is
    /// that the first stretch of a process (kernel compilation, autotune) is
    /// not representative, and any candidate sampled during it is charged
    /// costs that belong to the process, not the plan.
    fn warm(&mut self) {
        let now = Instant::now();
        if let Some(previous) = self.last_fired {
            self.warm_intervals
                .push(now.duration_since(previous).as_secs_f64());
        }
        self.last_fired = Some(now);

        let n = self.warm_intervals.len();
        let mean = |xs: &[f64]| xs.iter().sum::<f64>() / xs.len() as f64;
        let stable = n >= WARMUP_WINDOW * 2 && {
            let last = mean(&self.warm_intervals[n - WARMUP_WINDOW..]);
            let previous = mean(&self.warm_intervals[n - 2 * WARMUP_WINDOW..n - WARMUP_WINDOW]);
            previous > 0.0 && ((last - previous).abs() / previous * 100.0) < WARMUP_TOLERANCE_PCT
        };
        if stable || n >= WARMUP_MAX_STEPS {
            // The warming period doubled as the discovery window: every merge
            // Burn accepted while we watched is the candidate space.
            let mut merges = control::take_recorded_merges();
            merges.sort_unstable();
            merges.dedup();
            self.discovered_merges = merges.iter().map(|m| *m as u32).collect();

            // Always greedy forward selection at runtime, never exhaustive.
            // Exhaustive enumeration is exponential — eight boundaries is 256
            // candidates and thousands of live steps — and even at five
            // boundaries it cost 33 candidates where rounds cost seven:
            // measured on the MLP, the exhaustive space pushed settling to
            // step 511 where rounds reach the same winner in ~140. For zero
            // or one boundary the two construct identical sets, so nothing
            // is lost on the small graphs. The bench keeps the exhaustive
            // space; ground truth is its job, live cheapness is this one's.
            self.round_base.clear();
            self.candidates =
                enumerate_forward_round(&self.round_base, &self.discovered_merges, true);
            if self.candidates.len() < 2 {
                self.fall_back("no alternative partitions exist for this graph");
                return;
            }
            self.samples = vec![Vec::new(); self.candidates.len()];
            self.dropped = vec![false; self.candidates.len()];
            self.finalist_round = false;
            self.status = PlannerStatus::Sampling;
            self.pass = 0;
            self.apply(0);
        }
    }

    /// The first non-dropped candidate at or after `from`, if any.
    fn next_live_candidate(&self, from: usize) -> Option<usize> {
        (from..self.candidates.len()).find(|i| !self.dropped.get(*i).copied().unwrap_or(false))
    }

    /// The pilot's window is deliberately short; the full passes are not.
    fn window_for_pass(&self) -> u64 {
        if self.pass == 0 {
            PILOT_EXECUTIONS
        } else {
            EXECUTIONS_PER_CANDIDATE
        }
    }

    /// Successive halving: after the pilot pass, eliminate every candidate
    /// whose mean step time sits more than [`DROP_IF_BEHIND_PCT`] behind the
    /// fastest one seen so far.
    ///
    /// The baseline is never dropped, however slow: it is the reference the
    /// settle gate compares against, and on a workload where Burn's own pick
    /// is the catastrophe (the MLP at width 1025 loses 19% to unfused) it
    /// still has to be measured to be beaten honestly.
    ///
    /// A candidate with no samples is kept, not dropped — missing data is not
    /// evidence of slowness.
    fn drop_hopeless_candidates(&mut self) {
        let pilot_mean = |by_pass: &Vec<Vec<Duration>>| -> Option<f64> {
            let pilot = by_pass.first()?;
            if pilot.is_empty() {
                return None;
            }
            Some(pilot.iter().map(|d| d.as_secs_f64()).sum::<f64>() / pilot.len() as f64)
        };

        let Some(best) = self
            .samples
            .iter()
            .filter_map(pilot_mean)
            .min_by(|a, b| a.total_cmp(b))
        else {
            return;
        };

        let cutoff = best * (1.0 + DROP_IF_BEHIND_PCT / 100.0);
        for (i, by_pass) in self.samples.iter().enumerate() {
            if self.candidates.get(i).is_some_and(|c| c.is_baseline()) {
                continue;
            }
            if let Some(mean) = pilot_mean(by_pass)
                && mean > cutoff
                && let Some(flag) = self.dropped.get_mut(i)
            {
                *flag = true;
            }
        }
    }

    fn sample(&mut self) {
        let now = Instant::now();
        self.executions_on_active += 1;

        if self.executions_on_active > SETTLE_AFTER_SWITCH
            && let Some(previous) = self.last_fired
            && let Some(by_pass) = self.samples.get_mut(self.active)
        {
            let pass = self.pass as usize;
            while by_pass.len() <= pass {
                by_pass.push(Vec::new());
            }
            by_pass[pass].push(now.duration_since(previous));
        }
        self.last_fired = Some(now);

        if self.executions_on_active < self.window_for_pass() {
            return;
        }

        if let Some(next) = self.next_live_candidate(self.active + 1) {
            self.apply(next);
            return;
        }

        // End of a rotation. Pass 0 is the pilot: cull before the full passes
        // start, so the expensive windows are spent on survivors only.
        if self.pass == 0 {
            self.drop_hopeless_candidates();
        }
        self.pass += 1;
        // One pilot rotation plus SAMPLING_PASSES full rotations — doubled
        // when a marginal result earned a finalist round.
        let last_pass = if self.finalist_round {
            SAMPLING_PASSES * 2
        } else {
            SAMPLING_PASSES
        };
        if self.pass <= last_pass {
            // Between full passes, a decisive winner ends sampling early —
            // at the stricter early threshold, and never mid-finalist-round.
            if self.pass >= 2 && !self.finalist_round && self.settle(true) {
                return;
            }
            match self.next_live_candidate(0) {
                Some(first) => self.apply(first),
                None => self.fall_back("every candidate was dropped, baseline included"),
            }
            return;
        }
        self.settle(false);
    }

    /// Evaluate the evidence and, if it licenses a decision, act on it.
    ///
    /// `early = true` is the pass-boundary look: it demands the stricter
    /// [`EARLY_DECIDE_SIGMA`] with unanimity across completed passes, never
    /// opens a finalist round, and returns `false` (deciding nothing) when
    /// the bar is not met. `early = false` is the final look at the end of
    /// all passes: 3σ plus majority, the finalist round available, and it
    /// always concludes — settling on the baseline when nothing beat it.
    /// Returns whether a decision (settle or greedy round advance) was made.
    fn settle(&mut self, early: bool) -> bool {
        let baseline_index = self
            .candidates
            .iter()
            .position(|c| c.is_baseline())
            .unwrap_or(0);

        // Mean time per step, not the median.
        //
        // The bench uses a median, and correctly: it times a controlled unit
        // and a median is the right defence against a thermal spike. Here the
        // samples are intervals between hook firings, and a median of those
        // measures *typical interval latency* — which barely moves when total
        // throughput changes by a few percent. Measured: with a median the
        // planner could not see the 4.22% difference on attention that the
        // bench resolves at 5.3× signal-to-noise.
        //
        // The gate compares MEANS, so it is judged against the uncertainty of
        // a mean — the standard error, √n tighter than the raw spread. The
        // previous gate demanded the difference beat the raw per-step p5–p95
        // band, which threw away that factor of √n: a 4.2% real difference
        // died against a raw band it could never clear, while the mean it
        // moved was resolvable all along. That was the runtime path's
        // sensitivity gap.
        struct CandidateStats {
            mean_ms: f64,
            se_ms: f64,
            /// Mean per full pass (the pilot excluded — three samples of
            /// shared-drift data would dilute the comparison it exists for).
            pass_means: Vec<Option<f64>>,
        }
        let stats_for = |by_pass: &Vec<Vec<Duration>>| -> Option<CandidateStats> {
            let all: Vec<f64> = by_pass
                .iter()
                .flatten()
                .map(|d| d.as_secs_f64() * 1e3)
                .collect();
            if all.is_empty() {
                return None;
            }
            let n = all.len() as f64;
            let mean = all.iter().sum::<f64>() / n;
            let var = all.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0).max(1.0);
            let se = (var / n).sqrt();
            let pass_means = by_pass
                .iter()
                .skip(1)
                .map(|pass| {
                    if pass.is_empty() {
                        None
                    } else {
                        Some(pass.iter().map(|d| d.as_secs_f64() * 1e3).sum::<f64>()
                            / pass.len() as f64)
                    }
                })
                .collect();
            Some(CandidateStats {
                mean_ms: mean,
                se_ms: se,
                pass_means,
            })
        };

        let Some(base) = self.samples.get(baseline_index).and_then(stats_for) else {
            self.fall_back("baseline collected no samples");
            return true;
        };

        // A candidate must beat the baseline across rotated passes — a
        // majority on the final look, unanimously on an early one. Thermal
        // drift is shared within a pass, so the per-pass comparison cancels
        // it, the same protection the bench buys with interleaving.
        let passes_agree = |c: &CandidateStats| -> bool {
            let mut wins = 0i32;
            let mut losses = 0i32;
            for (cm, bm) in c.pass_means.iter().zip(base.pass_means.iter()) {
                if let (Some(cm), Some(bm)) = (cm, bm) {
                    if cm < bm {
                        wins += 1;
                    } else {
                        losses += 1;
                    }
                }
            }
            if early {
                wins > 0 && losses == 0
            } else {
                wins > losses
            }
        };
        let decide_sigma = if early {
            EARLY_DECIDE_SIGMA
        } else {
            DECIDE_SIGMA
        };

        // Proven winner, and best merely-suggestive candidate, tracked apart.
        let mut best: Option<(usize, f64)> = None;
        let mut marginal: Option<(usize, f64)> = None;
        for (i, by_pass) in self.samples.iter().enumerate() {
            if i == baseline_index || self.dropped.get(i).copied().unwrap_or(false) {
                continue;
            }
            let Some(c) = stats_for(by_pass) else { continue };
            if !c.mean_ms.is_finite() || base.mean_ms <= 0.0 {
                continue;
            }
            let delta_pct = (c.mean_ms - base.mean_ms) / base.mean_ms * 100.0;
            let se_diff_pct =
                (c.se_ms.powi(2) + base.se_ms.powi(2)).sqrt() / base.mean_ms * 100.0;
            if delta_pct >= 0.0 || !se_diff_pct.is_finite() {
                continue;
            }
            // 3σ (5σ on an early look), because ~2ⁿ candidates are tested per
            // selection: at looser thresholds a phantom winner per run is a
            // statistical guarantee, and three wins at 1.8%, 1.6% and 1.2% in
            // this project's history evaporated on reproduction.
            if -delta_pct > decide_sigma * se_diff_pct && passes_agree(&c) {
                match best {
                    Some((_, best_ms)) if best_ms <= c.mean_ms => {}
                    _ => best = Some((i, c.mean_ms)),
                }
            } else if !early && -delta_pct > EXPLORE_SIGMA * se_diff_pct {
                match marginal {
                    Some((_, m_ms)) if m_ms <= c.mean_ms => {}
                    _ => marginal = Some((i, c.mean_ms)),
                }
            }
        }

        // An early look that found nothing decisive decides nothing.
        if early && best.is_none() {
            return false;
        }

        // Suggestive but unproven, and the head-to-head has not run yet:
        // drop everyone except the baseline and the best marginal candidate,
        // and keep sampling just those two. n rises, the standard error
        // falls, and the marginal case resolves itself instead of being
        // guessed either way.
        if best.is_none()
            && !self.finalist_round
            && let Some((finalist, _)) = marginal
        {
            self.finalist_round = true;
            for (i, flag) in self.dropped.iter_mut().enumerate() {
                if i != baseline_index && i != finalist {
                    *flag = true;
                }
            }
            match self.next_live_candidate(0) {
                Some(first) => self.apply(first),
                None => self.fall_back("finalist round emptied the candidate set"),
            }
            return true;
        }

        let chosen = best.map(|(i, _)| i).unwrap_or(baseline_index);

        // Greedy mode: a cut-set candidate beating the round's reference does
        // not end selection — it seeds the next round, where each remaining
        // cut is tried on top of it. Selection ends when the reference holds
        // (nothing beat it), when the winner is the unfused endpoint (not a
        // cut set, cannot be refined), or when no cuts remain to add.
        if chosen != baseline_index
            && let Some(winner) = self.candidates.get(chosen)
            && matches!(winner.control, PlanControl::VetoMerges(_))
        {
            let new_base = winner.cuts();
            let cuts_remain = self.discovered_merges.iter().any(|c| !new_base.contains(c));
            if cuts_remain {
                self.round_base = new_base;
                self.candidates =
                    enumerate_forward_round(&self.round_base, &self.discovered_merges, false);
                self.samples = vec![Vec::new(); self.candidates.len()];
                self.dropped = vec![false; self.candidates.len()];
                self.finalist_round = false;
                self.pass = 0;
                self.apply(0);
                return true;
            }
        }

        self.record_settled_choice(chosen);
        self.apply(chosen);
        self.status = PlannerStatus::Settled;
        // Counted in synchronisations, which is effectively training steps now
        // that the hook fires at `sync`. Five thousand steps between re-checks
        // is frequent enough to catch genuine drift and rare enough that a
        // stable workload converges towards paying nothing.
        self.drift = DriftTracker::new(5_000);
        true
    }

    /// Lock in a winner and reopen the equivalence question for it.
    ///
    /// Every settle passes through here, which is what makes the reset
    /// automatic: a drift-triggered re-selection that settles again — on the
    /// same candidate or a different one — starts unverified rather than
    /// inheriting the verdict earned by the previous episode. The workload may
    /// have moved, and a verdict is about a computation rather than about a
    /// candidate index.
    fn record_settled_choice(&mut self, chosen: usize) {
        self.winner = Some(chosen);
        self.equivalence = if self.candidates.get(chosen).is_some_and(|c| c.is_baseline()) {
            // Nothing to compare against: the framework's plan is the
            // reference, so it cannot disagree with itself.
            EquivalenceState::Vacuous
        } else {
            EquivalenceState::Unverified
        };
    }

    /// Whether a settled, self-chosen plan is still waiting on its verdict.
    fn needs_verification(&self) -> bool {
        self.status == PlannerStatus::Settled && self.equivalence == EquivalenceState::Unverified
    }

    /// Open a verification episode, returning the winner to be probed.
    ///
    /// Refuses to open a second episode while one is in flight. Two concurrent
    /// episodes would probe across each other's `apply_reference_plan()`, so
    /// each would fingerprint a plan the other had just swapped out — and the
    /// first to finish would clear the flag under the second, reopening the
    /// planner mid-probe. The reachable trigger is a probe that itself calls
    /// back into verification; the guard costs one comparison.
    fn begin_verification(&mut self) -> Option<usize> {
        if self.verifying {
            return None;
        }
        let winner = self.winner?;
        self.verifying = true;
        Some(winner)
    }

    /// Close an episode on a verdict, and act on it.
    ///
    /// Acceptance re-applies the winner — the reference plan is in force at
    /// this point, having just been probed — and records what was proven.
    /// Rejection is a **hard gate**: the plan is abandoned for the rest of the
    /// process rather than kept with a warning attached, because a faster
    /// answer that is a different answer is not a faster answer.
    fn conclude_verification(
        &mut self,
        winner: usize,
        verdict: EquivalenceVerdict,
        plans_observed_distinct: bool,
    ) -> VerificationOutcome {
        // The candidate set must still be the one that was probed. If anything
        // replaced the planner mid-episode — `install()` is documented as safe
        // to call unconditionally, which makes this reachable — then re-applying
        // by index would silently miss, `apply()` would fall back internally,
        // and this function would still report `Accepted`. An acceptance that
        // did not actually re-apply the winner is the one outcome here that
        // would be a lie rather than a failure.
        if self.candidates.get(winner).is_none() {
            return self.abandon_verification("the candidate set changed mid-verification");
        }

        // A disagreement between two probes that were NOT observed to execute
        // differently does not indict the plan — it indicts the probe. The
        // likeliest cause is a probe that is not a deterministic function of
        // fixed state: dropout, a stochastic layer, a resampled input. Calling
        // that "the plan changed the answer" would be a causal claim the
        // evidence cannot support, and it is the claim a user would file a bug
        // against. So it is reported as a failed check rather than a rejection.
        if !verdict.is_acceptable() && !plans_observed_distinct {
            return self.abandon_verification(format!(
                "the probe is not a deterministic function of fixed state — its output \
                 changed ({}) while the two plans were never observed to execute \
                 differently, so this says nothing about the plan",
                verdict.describe()
            ));
        }

        let outcome = if verdict.is_acceptable() {
            self.apply(winner);
            VerificationOutcome::Accepted {
                verdict: verdict.clone(),
                plans_observed_distinct,
            }
        } else {
            self.fall_back(format!("winner rejected — {}", verdict.describe()));
            VerificationOutcome::Rejected(verdict.clone())
        };
        self.equivalence = EquivalenceState::Judged {
            verdict,
            plans_observed_distinct,
        };
        self.finish_verification();
        outcome
    }

    /// Abandon an episode that could not reach a verdict.
    ///
    /// This is not a numerical judgement and must never be reported as one.
    /// The framework's plan goes back in force for the same reason every other
    /// failure route here does: the worst outcome of adaptive mode is that it
    /// achieved nothing.
    fn abandon_verification(&mut self, why: impl Into<String>) -> VerificationOutcome {
        let why = why.into();
        self.fall_back(format!("verification abandoned — {why}"));
        self.finish_verification();
        VerificationOutcome::Failed(why)
    }

    /// Reopen the planner to the application's executions.
    ///
    /// The clock reset is the part worth stating: the probe pauses the loop for
    /// two forward passes, and an un-reset `last_fired` would hand that pause
    /// to the next real step as though the step itself had been slow.
    fn finish_verification(&mut self) {
        self.verifying = false;
        self.last_fired = None;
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
                    "chose {} — {} · {}",
                    c.kind.label(),
                    c.render_clusters(&self.discovered_merges),
                    self.describe_equivalence()
                ),
                None => "settled on an unknown candidate".into(),
            },
            (status, _) => format!("{status:?}"),
        }
    }

    /// The numerical standing of the choice, in the same breath as the choice.
    ///
    /// An unverified plan says so. This is the whole reason the state is not a
    /// boolean: a report that silently omitted the check would read exactly
    /// like one that passed it, and the difference is the entire claim.
    fn describe_equivalence(&self) -> String {
        match &self.equivalence {
            EquivalenceState::Unverified => {
                "equivalence unverified — no probe supplied".into()
            }
            EquivalenceState::Vacuous => "equivalence vacuous — this is the reference".into(),
            EquivalenceState::Judged {
                verdict,
                plans_observed_distinct,
            } => match (verdict.is_acceptable(), plans_observed_distinct) {
                (true, true) => format!("equivalence verified, {}", verdict.describe()),
                // The comparison agreed, but nothing established that it
                // compared two different things. Saying "verified" here would
                // be the exact overstatement this project has retracted before.
                (true, false) => format!(
                    "equivalence inconclusive, {} — but both probes dispatched \
                     identically, so the plans were never observed to differ",
                    verdict.describe()
                ),
                // Unreachable through `describe_choice`, which matches
                // `FellBack` first, but reachable through the public
                // `equivalence()` accessor — and rendering a failure as
                // "verified" is not a thing to leave one match arm away.
                (false, _) => format!("equivalence FAILED, {}", verdict.describe()),
            },
        }
    }

    /// What the equivalence gate currently knows.
    pub fn equivalence(&self) -> &EquivalenceState {
        &self.equivalence
    }
}

static PLANNER: Mutex<Option<AdaptivePlanner>> = Mutex::new(None);

/// Register the planner with Burn. Returns whether registration succeeded.
pub(crate) fn install() -> bool {
    *PLANNER.lock().unwrap_or_else(|e| e.into_inner()) = Some(AdaptivePlanner::new());

    // Armed before any execution, because Burn's main exploration — where
    // nearly every accepted merge happens — runs during step 1, and the hook
    // below fires only at the first sync, after that exploration is over.
    control::start_recording_merges();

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

/// Run something against the installed planner, if there is one.
///
/// A poisoned lock means a previous hook panicked. Recovering the guard rather
/// than propagating keeps the promise that adaptive mode cannot take down a
/// training run — the same reasoning the hook itself uses.
///
/// **The lock is held only for the duration of `f`, and `f` must not run a
/// probe.** The hook takes this same lock and `Mutex` is not reentrant, so a
/// probe called from inside would deadlock the training loop.
fn with_planner<T>(f: impl FnOnce(&mut AdaptivePlanner) -> T) -> Option<T> {
    let mut guard = PLANNER.lock().unwrap_or_else(|e| e.into_inner());
    guard.as_mut().map(f)
}

/// Inspect the planner's current state.
pub fn status() -> Option<PlannerStatus> {
    with_planner(|p| p.status())
}

/// A one-line description of what the planner decided, including whether its
/// choice has been proven numerically equivalent to the framework's.
pub fn describe_choice() -> Option<String> {
    with_planner(|p| p.describe_choice())
}

/// How many distinct merge boundaries discovery found, once it has finished.
///
/// `None` while still `Discovering` or `Warming`, because the discovery window
/// runs to the end of warming and a count read before then is a count of the
/// part of the graph that happened to have executed — the exact mistake that
/// once had the planner enumerate boundaries `{2,3}` of eight and race a
/// two-candidate space the winner was never in.
///
/// It exists because the size of the plan space is the first thing anyone asks
/// about a new workload, and the only alternatives were reading it out of
/// `describe_choice`'s rendered cluster string or turning on `BLAZE_LOG_MERGES`
/// — which writes to stdout from inside the region a caller is timing, and this
/// project has measured what that costs: a median moving 0.4886 to 0.6828 ms
/// and a noise band going from 8.5% to 22.5%.
pub fn discovered_boundary_count() -> Option<usize> {
    with_planner(|p| match p.status() {
        PlannerStatus::Discovering | PlannerStatus::Warming => None,
        _ => Some(p.discovered_merges.len()),
    })
    .flatten()
}

/// Whether the planner has settled on a plan of its own that no probe has yet
/// judged.
///
/// Cheap enough to call every step, which is how it is meant to be used: a
/// caller polls it after each synchronisation and supplies a probe when it
/// turns true. Polling rather than a one-shot check is what makes a
/// drift-triggered re-selection get re-verified for free — the planner
/// re-settles, the flag reopens, the next poll catches it.
pub fn settled_choice_needs_verification() -> bool {
    with_planner(|p| p.needs_verification()).unwrap_or(false)
}

/// Put the framework's own plan in force, for the reference probe.
///
/// The generation bump is the load-bearing half, exactly as it is everywhere
/// else here: Burn explores a graph once and serves the cached plan forever,
/// so clearing the mask without invalidating the cache changes nothing while
/// appearing to work. This project has produced three separate controls that
/// ran clean while changing nothing, and a silently ineffective reference plan
/// would make every verdict a comparison of the winner against itself — which
/// passes, always, and means nothing.
fn apply_reference_plan() {
    control::set_veto_mask(0);
    control::set_fusion_disabled(false);
    control::bump_plan_generation();
}

/// Restores the planner if a probe unwinds.
///
/// A panicking probe is the caller's problem; a planner left flagged as
/// verifying is ours. It would no-op for the remainder of the process while
/// still reporting a settled choice — selection silently dead, the report
/// unchanged. Disarmed on every normal path.
struct VerificationEpisode {
    armed: bool,
}

impl Drop for VerificationEpisode {
    fn drop(&mut self) {
        if self.armed {
            with_planner(|p| p.abandon_verification("the probe panicked"));
        }
    }
}

/// Prove the settled choice computes what the framework's plan computes, and
/// reject it if it does not.
///
/// `probe` must run one forward pass of the application's own model and return
/// a fingerprint of its output. It is called **twice**: once with the winner in
/// force, once with the framework's plan in force. Nothing else about the
/// application is touched, and the model is not modified — a fingerprint is a
/// read.
///
/// # The probe's contract: deterministic given fixed state
///
/// The method rests entirely on the two calls differing *only* because the
/// plan differs. A probe carrying dropout, a stochastic layer or a freshly
/// sampled input breaks that — and it matters precisely because this planner
/// advertises itself as living inside a training loop, where a stochastic
/// forward path is the default rather than the exception. Put the model in
/// evaluation mode, or hold a fixed input and a fixed seed, for the probe's
/// duration.
///
/// Violating it is **detected rather than silently believed**. The dispatch
/// tally taken around each probe establishes whether the two plans were
/// observed to execute differently, so an output that changes while the plan
/// demonstrably did not is reported as a non-deterministic probe rather than
/// as a plan that changed the answer. That distinction is the difference
/// between a true statement and a false accusation.
///
/// # The order, and why there is no warm-up between the two probes
///
/// The winner is already in force when this is called, so it is probed first
/// and the reference is applied second. No settle steps are inserted between
/// the switch and the reference probe: arithmetic does not warm up. Only
/// *timing* needs a warm plan, and nothing here is timed.
///
/// # What each outcome means for the run
///
/// Acceptance re-applies the winner and the run continues under it. Rejection
/// is permanent — the planner falls back to the framework's plan and stays
/// there, because a plan that changes the answer cannot be made acceptable by
/// being fast. A failure to complete the check falls back too, but says so as
/// a failure rather than as a rejection.
pub fn verify_settled_choice(probe: &mut dyn FnMut() -> OutputFingerprint) -> VerificationOutcome {
    let Some(winner) = with_planner(|p| {
        if p.needs_verification() {
            p.begin_verification()
        } else {
            None
        }
    })
    .flatten() else {
        return VerificationOutcome::NothingToVerify;
    };

    let mut episode = VerificationEpisode { armed: true };

    // The lock is deliberately not held across either probe. A probe is free
    // to synchronise, a sync fires the hook, and the hook takes this same
    // non-reentrant lock — holding it here would hang the training loop.
    //
    // The dispatch tally around each probe is what stops this being a fourth
    // control that runs clean while changing nothing. Different partitions
    // dispatch different numbers of strategies, so an unequal tally is
    // POSITIVE evidence that the two probes executed different plans. Equal
    // tallies prove nothing either way, and are reported as exactly that
    // rather than being quietly folded into a passing verdict.
    let _ = control::take_execution_tally();
    let under_winner = probe();
    let dispatches_under_winner = control::take_execution_tally();

    apply_reference_plan();
    let under_reference = probe();
    let dispatches_under_reference = control::take_execution_tally();

    let plans_observed_distinct = dispatches_under_winner != dispatches_under_reference;
    let verdict = under_winner.compare_to(&under_reference, equivalence_rtol());

    episode.armed = false;
    with_planner(|p| p.conclude_verification(winner, verdict, plans_observed_distinct)).unwrap_or_else(|| {
        // The planner cannot vanish — nothing un-installs it — but the
        // reference plan is in force at this point, so reporting a failure is
        // the honest description of the state the process is actually in.
        VerificationOutcome::Failed("the planner was not installed".into())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Serialises every test that touches the global planner or the Burn-side
    /// plan controls. Rust runs tests in parallel threads of one process, and
    /// both of those are process-wide state — without this the tests would
    /// interleave and fail for reasons that have nothing to do with the code.
    static TEST_LOCK: Mutex<()> = Mutex::new(());

    /// A fingerprint over one two-element row, so `predictions` has one entry
    /// and a flip is unambiguous.
    fn fingerprint(values: &[f32]) -> OutputFingerprint {
        OutputFingerprint::of(values, 2)
    }

    /// A planner settled on `chosen`, without a GPU anywhere near it.
    ///
    /// The candidates are real — built by the same enumeration the live path
    /// runs — rather than hand-assembled, so a change to the enumeration's
    /// ordering surfaces here rather than being papered over by a fixture that
    /// agrees with nothing.
    fn planner_settled_on(chosen: usize) -> AdaptivePlanner {
        let mut planner = AdaptivePlanner::new();
        planner.candidates = enumerate_forward_round(&[], &[4], true);
        planner.discovered_merges = vec![4];
        planner.samples = vec![Vec::new(); planner.candidates.len()];
        planner.dropped = vec![false; planner.candidates.len()];
        planner.status = PlannerStatus::Settled;
        planner.record_settled_choice(chosen);
        planner
    }

    fn install_for_test(planner: AdaptivePlanner) {
        *PLANNER.lock().unwrap_or_else(|e| e.into_inner()) = Some(planner);
    }

    /// Pins what the other tests assume about the fixture. If the enumeration
    /// ever stops putting the framework's own plan at index 0, every test
    /// below is testing something different from what its name says.
    #[test]
    fn the_fixture_indices_are_what_the_tests_assume() {
        let planner = planner_settled_on(1);
        assert!(
            planner.candidates[0].is_baseline(),
            "index 0 must be the framework's own plan"
        );
        assert!(
            !planner.candidates[1].is_baseline(),
            "index 1 must be a plan of our own choosing"
        );
    }

    // ---------------------------------------------------------- the no-op flag

    #[test]
    fn a_running_probe_makes_the_hook_a_complete_no_op_while_sampling() {
        let mut planner = planner_settled_on(1);
        planner.status = PlannerStatus::Sampling;
        planner.pass = 1;
        planner.verifying = true;

        for _ in 0..50 {
            planner.on_execution();
        }

        // Without the flag every one of these firings would be attributed to
        // the active candidate, inventing fifty samples out of two forward
        // passes the application never asked for.
        assert_eq!(planner.executions_on_active, 0);
        assert!(planner.last_fired.is_none());
        assert!(planner.samples.iter().all(|by_pass| by_pass.is_empty()));
        assert_eq!(planner.status, PlannerStatus::Sampling);
    }

    #[test]
    fn a_running_probe_does_not_let_drift_reopen_selection() {
        let mut planner = planner_settled_on(1);
        // Due for a re-check on the very next step, so the guard is the only
        // thing standing between the probe and a re-selection.
        planner.drift = DriftTracker::new(1);
        planner.verifying = true;

        planner.on_execution();
        assert_eq!(planner.status, PlannerStatus::Settled);

        // …and the same planner does reopen once the probe is done, which is
        // what proves the assertion above tested the flag rather than a
        // tracker that was never going to fire.
        planner.verifying = false;
        planner.on_execution();
        assert_eq!(planner.status, PlannerStatus::Sampling);
    }

    // ------------------------------------------------------ the verdict states

    #[test]
    fn settling_on_the_framework_plan_is_vacuous_rather_than_verified() {
        let planner = planner_settled_on(0);
        assert_eq!(planner.equivalence, EquivalenceState::Vacuous);
        assert!(
            !planner.needs_verification(),
            "there is no second computation to compare against"
        );
    }

    #[test]
    fn a_choice_of_our_own_starts_unverified_and_says_so() {
        let planner = planner_settled_on(1);
        assert_eq!(planner.equivalence, EquivalenceState::Unverified);
        assert!(planner.needs_verification());
        assert!(
            planner.describe_choice().contains("unverified"),
            "an unverified choice must not read like a verified one: {}",
            planner.describe_choice()
        );
    }

    #[test]
    fn a_re_settle_reopens_the_equivalence_question() {
        let mut planner = planner_settled_on(1);
        planner.equivalence = EquivalenceState::Judged {
            verdict: EquivalenceVerdict::BitIdentical,
            plans_observed_distinct: true,
        };
        assert!(!planner.needs_verification());

        // What a drift-triggered re-selection ends in. The previous verdict
        // must not carry over: it was about a computation, not about an index.
        planner.record_settled_choice(1);
        assert_eq!(planner.equivalence, EquivalenceState::Unverified);
        assert!(planner.needs_verification());
    }

    // -------------------------------------------------------------- the gate

    #[test]
    fn an_identical_probe_accepts_the_winner_and_keeps_it_in_force() {
        let _serial = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        install_for_test(planner_settled_on(1));

        let mut probe = || fingerprint(&[1.0, 2.0, 3.0, 4.0]);
        let outcome = verify_settled_choice(&mut probe);

        // No real dispatches happen in a unit test, so the tally cannot
        // observe a plan change — and the reported state says so rather than
        // claiming a verification the setting could not support.
        assert_eq!(
            outcome,
            VerificationOutcome::Accepted {
                verdict: EquivalenceVerdict::BitIdentical,
                plans_observed_distinct: false,
            }
        );
        assert_eq!(status(), Some(PlannerStatus::Settled));
        let described = describe_choice().unwrap();
        assert!(
            described.contains("inconclusive") && described.contains("bit-identical"),
            "an agreement between two unobserved plans must not read as verified: {described}"
        );
    }

    #[test]
    fn an_agreement_between_observably_distinct_plans_reads_as_verified() {
        let mut planner = planner_settled_on(1);
        let outcome =
            planner.conclude_verification(1, EquivalenceVerdict::BitIdentical, true);

        assert_eq!(
            outcome,
            VerificationOutcome::Accepted {
                verdict: EquivalenceVerdict::BitIdentical,
                plans_observed_distinct: true,
            }
        );
        assert!(
            planner.describe_choice().contains("equivalence verified"),
            "got {}",
            planner.describe_choice()
        );
    }

    #[test]
    fn rounding_scale_drift_is_accepted_rather_than_rejected() {
        let _serial = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        install_for_test(planner_settled_on(1));

        // The unfused endpoint measured 1.54e-7 relative against the
        // framework's plan — f32 machine epsilon, and a legitimate consequence
        // of a reordered accumulation. Rejecting it would throw away correct
        // plans, which is the symmetric error to accepting a broken one.
        let mut call = 0;
        let mut probe = || {
            call += 1;
            if call == 1 {
                fingerprint(&[1.0000001, 2.0, 3.0, 4.0])
            } else {
                fingerprint(&[1.0, 2.0, 3.0, 4.0])
            }
        };
        let outcome = verify_settled_choice(&mut probe);

        assert!(
            matches!(
                outcome,
                VerificationOutcome::Accepted {
                    verdict: EquivalenceVerdict::WithinRounding { .. },
                    ..
                }
            ),
            "got {outcome:?}"
        );
        assert_eq!(status(), Some(PlannerStatus::Settled));
    }

    #[test]
    fn a_single_flipped_prediction_rejects_the_winner_and_falls_back() {
        let _serial = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        install_for_test(planner_settled_on(1));

        // The magnitudes barely move — a tolerance-only check waves this
        // through. The argmax of the second row flips, which is the
        // application-visible answer changing, and that is the hard gate.
        let mut call = 0;
        let mut probe = || {
            call += 1;
            if call == 1 {
                fingerprint(&[1.0, 2.0, 3.0001, 3.0000])
            } else {
                fingerprint(&[1.0, 2.0, 3.0000, 3.0001])
            }
        };
        let outcome = verify_settled_choice(&mut probe);

        // The plans were never observed to execute differently here — a unit
        // test dispatches nothing — so the honest reading of a changed output
        // is a non-deterministic probe, NOT a plan that changed the answer.
        // Accusing the plan would be a causal claim the evidence cannot carry.
        assert!(
            matches!(outcome, VerificationOutcome::Failed(_)),
            "an output change with no observed plan change indicts the probe, got {outcome:?}"
        );
        assert_eq!(status(), Some(PlannerStatus::FellBack), "it still falls back");
        let described = describe_choice().unwrap();
        assert!(
            described.contains("not a deterministic function"),
            "the reason must blame the probe rather than the plan: {described}"
        );
        assert!(
            !described.contains("winner rejected"),
            "must not assert the plan changed the answer: {described}"
        );
    }

    #[test]
    fn a_flipped_prediction_between_distinct_plans_rejects_the_winner_permanently() {
        // The same numerical disagreement, but with the two plans OBSERVED to
        // execute differently. Now the plan is genuinely the thing indicted,
        // and the hard gate fires: rejection, permanently, never a warning.
        let mut planner = planner_settled_on(1);
        let changed = EquivalenceVerdict::Broken(
            "1 of 2 predictions changed — the plan changed the answer".into(),
        );
        let outcome = planner.conclude_verification(1, changed, true);

        assert!(
            matches!(outcome, VerificationOutcome::Rejected(_)),
            "got {outcome:?}"
        );
        assert_eq!(
            planner.status(),
            PlannerStatus::FellBack,
            "rejection is permanent, not a warning"
        );
        let described = planner.describe_choice();
        assert!(
            described.contains("rejected") && described.contains("predictions changed"),
            "the reason must name what differed: {described}"
        );
    }

    #[test]
    fn a_non_finite_output_is_rejected_as_broken() {
        // A NaN under an observably different plan. Non-finite means broken
        // rather than merely different, and no tolerance can rescue it.
        let mut planner = planner_settled_on(1);
        let outcome = planner.conclude_verification(
            1,
            EquivalenceVerdict::Broken("non-finite values present".into()),
            true,
        );

        assert!(
            matches!(
                outcome,
                VerificationOutcome::Rejected(EquivalenceVerdict::Broken(_))
            ),
            "got {outcome:?}"
        );
        assert_eq!(planner.status(), PlannerStatus::FellBack);
    }

    #[test]
    fn a_verdict_is_not_sought_twice_for_one_settle() {
        let _serial = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        install_for_test(planner_settled_on(1));

        assert!(settled_choice_needs_verification());

        // A `Cell` rather than a plain counter: the closure holds a mutable
        // borrow for as long as it is callable, and the count has to be
        // readable between the two calls.
        let calls = std::cell::Cell::new(0);
        let mut probe = || {
            calls.set(calls.get() + 1);
            fingerprint(&[1.0, 2.0, 3.0, 4.0])
        };
        verify_settled_choice(&mut probe);
        assert_eq!(
            calls.get(),
            2,
            "one probe under the winner, one under the reference"
        );

        assert!(
            !settled_choice_needs_verification(),
            "a judged choice must not be re-probed every step"
        );
        assert_eq!(
            verify_settled_choice(&mut probe),
            VerificationOutcome::NothingToVerify
        );
        assert_eq!(calls.get(), 2, "the second call must not have probed at all");
    }

    #[test]
    fn a_vacuous_choice_is_never_probed() {
        let _serial = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        install_for_test(planner_settled_on(0));

        let mut calls = 0;
        let mut probe = || {
            calls += 1;
            fingerprint(&[1.0, 2.0, 3.0, 4.0])
        };

        assert!(!settled_choice_needs_verification());
        assert_eq!(
            verify_settled_choice(&mut probe),
            VerificationOutcome::NothingToVerify
        );
        assert_eq!(calls, 0);
    }

    #[test]
    fn an_unsettled_planner_is_never_probed() {
        let _serial = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut planner = planner_settled_on(1);
        planner.status = PlannerStatus::Sampling;
        install_for_test(planner);

        let mut calls = 0;
        let mut probe = || {
            calls += 1;
            fingerprint(&[1.0, 2.0, 3.0, 4.0])
        };

        assert!(!settled_choice_needs_verification());
        assert_eq!(
            verify_settled_choice(&mut probe),
            VerificationOutcome::NothingToVerify
        );
        assert_eq!(calls, 0, "mid-selection there is no choice to verify yet");
    }

    #[test]
    fn a_second_episode_cannot_open_while_one_is_in_flight() {
        let _serial = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        install_for_test(planner_settled_on(1));

        // A probe that calls back into verification. Without the guard both
        // episodes probe across each other's reference-plan switch, so each
        // fingerprints a plan the other just swapped out, and the first to
        // finish clears the flag under the second.
        let inner: std::cell::RefCell<Option<VerificationOutcome>> =
            std::cell::RefCell::new(None);
        let mut probe = || {
            if inner.borrow().is_none() {
                let mut reentrant = || fingerprint(&[1.0, 2.0, 3.0, 4.0]);
                let nested = verify_settled_choice(&mut reentrant);
                *inner.borrow_mut() = Some(nested);
            }
            fingerprint(&[1.0, 2.0, 3.0, 4.0])
        };
        let outcome = verify_settled_choice(&mut probe);

        assert_eq!(
            inner.into_inner(),
            Some(VerificationOutcome::NothingToVerify),
            "the re-entrant call must decline rather than open a parallel episode"
        );
        assert!(matches!(outcome, VerificationOutcome::Accepted { .. }));
    }

    #[test]
    fn a_candidate_set_replaced_mid_episode_fails_rather_than_claiming_acceptance() {
        let _serial = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        install_for_test(planner_settled_on(1));

        // What `install()` landing mid-episode does: the winner index no longer
        // addresses anything. Re-applying would silently miss, and reporting
        // `Accepted` would claim a plan was put back in force when it was not —
        // the one outcome here that would be a lie rather than a failure.
        let mut probe = || {
            with_planner(|p| p.candidates.clear());
            fingerprint(&[1.0, 2.0, 3.0, 4.0])
        };
        let outcome = verify_settled_choice(&mut probe);

        assert!(
            matches!(outcome, VerificationOutcome::Failed(_)),
            "got {outcome:?}"
        );
        assert_eq!(status(), Some(PlannerStatus::FellBack));
        let (verifying, _) = with_planner(|p| (p.verifying, ())).unwrap();
        assert!(!verifying);
    }

    #[test]
    fn the_planner_is_reopened_after_an_episode_whatever_the_verdict() {
        let _serial = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());

        for flip in [false, true] {
            install_for_test(planner_settled_on(1));
            let mut call = 0;
            let mut probe = || {
                call += 1;
                if flip && call == 1 {
                    fingerprint(&[1.0, 2.0, 3.0001, 3.0000])
                } else {
                    fingerprint(&[1.0, 2.0, 3.0000, 3.0001])
                }
            };
            verify_settled_choice(&mut probe);

            // Leaving `verifying` set would silently kill the planner for the
            // rest of the process: it would keep reporting a settled choice
            // while ignoring every execution that followed.
            let (verifying, clock) =
                with_planner(|p| (p.verifying, p.last_fired.is_some())).unwrap();
            assert!(!verifying, "flip={flip}");
            assert!(!clock, "the interval clock must not carry the probe's pause");
        }
    }
}
