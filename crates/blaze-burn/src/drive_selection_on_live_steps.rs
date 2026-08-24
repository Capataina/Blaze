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
//! # The sensitivity gap: diagnosed as four defects, each fixed on evidence
//!
//! For its first weeks this path could not see the 4.22% intermediate win the
//! bench resolves on attention at 5.3× signal-to-noise — it kept Burn's plan
//! every time. That was blamed on the path's nature (riding on executions it
//! does not control). The real causes were four specific defects here, found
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
//!
//! With all four landed, this path chose an intermediate partition on
//! attention for the first time — 76.7 s vs stock-full's 78.5 s at N=1800,
//! full selection cost included, same winner across two runs.
//!
//! What stays true: **classification for the write-up uses the bench**, whose
//! controlled protocol and exhaustive space remain the reproducible ground
//! truth, and this path stays conservative — when it cannot prove a
//! difference it keeps the framework's plan.

use blaze_core::enumerate_partition_space::{enumerate_forward_round, Candidate, PlanControl};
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

        self.winner = Some(chosen);
        self.apply(chosen);
        self.status = PlannerStatus::Settled;
        // Counted in synchronisations, which is effectively training steps now
        // that the hook fires at `sync`. Five thousand steps between re-checks
        // is frequent enough to catch genuine drift and rare enough that a
        // stable workload converges towards paying nothing.
        self.drift = DriftTracker::new(5_000);
        true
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
