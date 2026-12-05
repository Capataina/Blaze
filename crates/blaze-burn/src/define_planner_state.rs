//! Planner state, tuning constants, and user-facing outcome descriptions.

use crate::persist_plan_cache::{
    CacheLookup, CachedEquivalenceVerdict, CachedPlanControl, CachedPlanEntry, PlanCacheConfig,
    RuntimeContractBinding, StoredContract, invalidate_cached_plan, lookup_cached_plan,
    save_cached_plan,
};
use crate::render_live_terminal_trace::TerminalTraceRenderer;
use blaze_core::confirm_plan_changed::PlanSignature;
use blaze_core::enumerate_partition_space::{Candidate, CandidateKind, PlanControl};
use blaze_core::track_selection_drift::DriftTracker;
use blaze_core::{EquivalenceVerdict, SelectionBudget};
use burn_fusion::blaze_plan_control as control;
use burn_std::config::fusion::TraceMode;
use std::time::{Duration, Instant};

/// Training steps (hook synchronisations) each surviving candidate receives per full pass.
pub(crate) const EXECUTIONS_PER_CANDIDATE: u64 = 10;

/// Full rotated passes over surviving candidates before settling.
pub(crate) const SAMPLING_PASSES: u32 = 3;

/// Rotated passes used for a cheap two-arm winner-vs-runner-up drift check.
pub(crate) const DRIFT_RECHECK_PASSES: u32 = 2;

/// Steps discarded right after switching plans so cache re-exploration is not
/// charged to the incoming candidate.
pub(crate) const SETTLE_AFTER_SWITCH: u64 = 2;

/// Steps each candidate receives in pass 0 (the successive-halving pilot).
/// Two settle steps are discarded, leaving three usable samples to cull duds.
pub(crate) const PILOT_EXECUTIONS: u64 = SETTLE_AFTER_SWITCH + 3;

/// Percent slower than the fastest pilot candidate required before culling.
pub(crate) const DROP_IF_BEHIND_PCT: f64 = 50.0;

/// Standard-error multiple required to declare a winner on the final look.
pub(crate) const DECIDE_SIGMA: f64 = 3.0;

/// Standard-error multiple required to trigger a two-way finalist head-to-head.
pub(crate) const EXPLORE_SIGMA: f64 = 1.0;

/// Standard-error multiple (with unanimous pass wins) required to settle early.
pub(crate) const EARLY_DECIDE_SIGMA: f64 = 5.0;

/// Steps per window when checking whether cold-start compilation has stabilised.
pub(crate) const WARMUP_WINDOW: usize = 8;

/// Maximum percent drift between consecutive warm-up windows before sampling starts.
pub(crate) const WARMUP_TOLERANCE_PCT: f64 = 10.0;

/// Upper bound on warm-up steps before sampling proceeds unconditionally.
pub(crate) const WARMUP_MAX_STEPS: usize = 300;

/// Initial step interval before a settled choice is re-checked for drift.
pub(crate) const INITIAL_DRIFT_HORIZON: u64 = 5_000;

/// Maximum relative-ratio worsening across passes before a candidate is rejected
/// as a degrading trajectory (e.g. fast on step 1, slowing down by step 100).
pub(crate) const MAX_TRAJECTORY_DEGRADATION: f64 = 0.05;

/// Relative tolerance for the live equivalence gate, shared with `blaze-core`.
pub(crate) fn equivalence_rtol() -> f64 {
    SelectionBudget::runtime().equivalence_rtol
}

/// Apply a [`PlanControl`] to Burn's fusion controls without any 64-boundary ceiling.
///
/// Uses the lock-free `u64` bitmask when every boundary sits below 64, and
/// switches to the explicit boundary list when any cut lies at or above 64.
pub(crate) fn apply_plan_control(plan_control: &PlanControl) {
    match plan_control {
        PlanControl::VetoMerges(cuts) => {
            control::set_fusion_disabled(false);
            if cuts.is_empty() {
                control::set_veto_mask(0);
                control::set_veto_boundaries(None);
            } else if cuts.iter().all(|b| *b < 64) {
                let mask = cuts.iter().fold(0u64, |acc, b| acc | (1u64 << b));
                control::set_veto_mask(mask);
                control::set_veto_boundaries(None);
            } else {
                control::set_veto_mask(0);
                let list = cuts.iter().map(|&b| u64::from(b)).collect();
                control::set_veto_boundaries(Some(list));
            }
        }
        PlanControl::DisableFusion => {
            control::set_veto_mask(0);
            control::set_veto_boundaries(None);
            control::set_fusion_disabled(true);
        }
    }
    control::bump_plan_generation();
}

/// Restore Burn's default greedy fusion policy cleanly (clearing mask, boundary list, and disable flag).
pub(crate) fn restore_stock_plan_control() {
    control::set_veto_mask(0);
    control::set_veto_boundaries(None);
    control::set_fusion_disabled(false);
    control::bump_plan_generation();
}

/// Numerical verification standing of the settled choice.
#[derive(Debug, Clone, PartialEq)]
pub enum EquivalenceState {
    /// Settled on a non-baseline plan that no probe has judged yet.
    Unverified,
    /// Settled on Burn's default plan — nothing to compare against.
    Vacuous,
    /// A caller-supplied probe compared the winner against Burn's default plan.
    Judged {
        verdict: EquivalenceVerdict,
        /// Positive observational proof that the two probes dispatched differently.
        plans_observed_distinct: bool,
        /// Strategy dispatch counts observed under winner vs. reference probes.
        winner_dispatches: u64,
        reference_dispatches: u64,
    },
}

/// Outcome returned by [`crate::verify_settled_choice`].
#[derive(Debug, Clone, PartialEq)]
pub enum VerificationOutcome {
    /// Not settled, already judged, or settled on Burn's default plan.
    NothingToVerify,
    /// Winner computes the same answers and remains active.
    Accepted {
        verdict: EquivalenceVerdict,
        plans_observed_distinct: bool,
    },
    /// Winner diverged numerically and was permanently abandoned for Burn's plan.
    Rejected(EquivalenceVerdict),
    /// Verification could not reach a valid verdict; Burn's plan is in force.
    Failed(String),
}

/// Why a candidate was eliminated during sampling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DropReason {
    /// Eliminated after pass 0 for exceeding `DROP_IF_BEHIND_PCT` slower than the best pilot plan.
    PilotCull,
    /// Eliminated in pass 0 after observing an identical `PlanSignature` to an earlier candidate (`#1`).
    DuplicatePlan,
    /// Rejected at settle time because pass-over-pass latency degraded relative to baseline.
    DegradingTrajectory,
    /// Set aside after full passes so the baseline and single marginal finalist could race head-to-head.
    FinalistEliminated,
}

/// Lifecycle phase of the live adaptive planner.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlannerStatus {
    Discovering,
    /// Waiting for per-step latency to stabilise before comparing candidates.
    Warming,
    Sampling,
    Settled,
    /// Selection could not complete or was rejected; Burn's plan is active.
    FellBack,
}

/// Runtime state machine driving adaptive fusion selection across live steps.
pub struct AdaptivePlanner {
    pub(crate) status: PlannerStatus,
    pub(crate) candidates: Vec<Candidate>,
    /// Indexed `[candidate][pass]` so rotated passes share thermal drift.
    pub(crate) samples: Vec<Vec<Vec<Duration>>>,
    /// Parallel to `candidates`; records why a candidate was eliminated, if at all.
    pub(crate) dropped: Vec<Option<DropReason>>,
    /// Parallel to `candidates`; observed execution signature captured on first switch (`#1`).
    pub(crate) observed_signatures: Vec<Option<PlanSignature>>,
    /// Optional synthetic signatures injected by deterministic L1 tests.
    #[cfg(test)]
    pub(crate) test_signatures: Option<Vec<PlanSignature>>,
    /// Prevents looping the marginal-case head-to-head round.
    pub(crate) finalist_round: bool,
    /// True while running a cheap two-arm winner-vs-runner-up drift check.
    pub(crate) drift_recheck: bool,
    /// `(winner_idx, runner_up_idx)` tracked for cheap two-arm drift verification.
    pub(crate) drift_pair: Option<(usize, usize)>,
    /// Settled mean latencies `(winner_ms, runner_up_ms)` recorded at settle time for drift comparison.
    pub(crate) drift_baseline_ms: Option<(f64, f64)>,
    /// Step intervals observed during cold-start warm-up.
    pub(crate) warm_intervals: Vec<f64>,
    /// Cut set that every candidate in the current greedy round extends.
    pub(crate) round_base: Vec<u32>,
    /// 1-based greedy round counter for terminal telemetry.
    pub(crate) round_number: u32,
    pub(crate) active: usize,
    pub(crate) executions_on_active: u64,
    pub(crate) pass: u32,
    pub(crate) last_fired: Option<Instant>,
    pub(crate) discovered_merges: Vec<u32>,
    pub(crate) drift: DriftTracker,
    pub(crate) winner: Option<usize>,
    pub(crate) fallback_reason: Option<String>,
    pub(crate) equivalence: EquivalenceState,
    /// True while an external probe runs; makes the sync hook a complete no-op.
    pub(crate) verifying: bool,
    /// Cumulative sampling steps and wall-clock start spanning all rounds before settling.
    pub(crate) sampling_steps_paid: u64,
    pub(crate) sampling_started_at: Option<Instant>,
    pub(crate) sampling_elapsed_ms: f64,
    /// Round-1 full-fusion mean latency preserved across greedy refinement rounds
    /// so `VS STOCK` and payback always reference true Burn default, not a later incumbent.
    pub(crate) stock_baseline_ms: Option<f64>,
    pub(crate) settled_winner_ms: Option<f64>,
    pub(crate) settled_baseline_ms: Option<f64>,
    pub(crate) settled_sigma: Option<f64>,
    pub(crate) cache_config: PlanCacheConfig,
    pub(crate) contract_binding: Option<RuntimeContractBinding>,
    pub(crate) restored_from_cache: bool,
    pub(crate) tracer: TerminalTraceRenderer,
}

impl AdaptivePlanner {
    /// Construct a planner with disk caching disabled (isolated default for unit tests).
    #[cfg(test)]
    pub(crate) fn new(trace_mode: TraceMode) -> Self {
        Self::new_with_cache(
            trace_mode,
            PlanCacheConfig {
                enabled: false,
                ..PlanCacheConfig::default()
            },
        )
    }

    /// Construct a planner with explicit trace mode and contract-cache configuration.
    pub(crate) fn new_with_cache(trace_mode: TraceMode, cache_config: PlanCacheConfig) -> Self {
        Self {
            status: PlannerStatus::Discovering,
            candidates: Vec::new(),
            samples: Vec::new(),
            dropped: Vec::new(),
            observed_signatures: Vec::new(),
            #[cfg(test)]
            test_signatures: None,
            finalist_round: false,
            drift_recheck: false,
            drift_pair: None,
            drift_baseline_ms: None,
            warm_intervals: Vec::new(),
            round_base: Vec::new(),
            round_number: 1,
            active: 0,
            executions_on_active: 0,
            pass: 0,
            last_fired: None,
            discovered_merges: Vec::new(),
            drift: DriftTracker::new(INITIAL_DRIFT_HORIZON),
            winner: None,
            fallback_reason: None,
            equivalence: EquivalenceState::Unverified,
            verifying: false,
            sampling_steps_paid: 0,
            sampling_started_at: None,
            sampling_elapsed_ms: 0.0,
            stock_baseline_ms: None,
            settled_winner_ms: None,
            settled_baseline_ms: None,
            settled_sigma: None,
            cache_config,
            contract_binding: None,
            restored_from_cache: false,
            tracer: TerminalTraceRenderer::new(trace_mode),
        }
    }

    pub fn status(&self) -> PlannerStatus {
        self.status
    }

    pub fn fallback_reason(&self) -> Option<&str> {
        self.fallback_reason.as_deref()
    }

    pub fn equivalence(&self) -> &EquivalenceState {
        &self.equivalence
    }

    pub fn was_restored_from_cache(&self) -> bool {
        self.restored_from_cache
    }

    /// Bind an explicit [`RuntimeContractBinding`] and immediately warm-start
    /// from `.blaze/plans.json` if the stored validity contract holds.
    pub(crate) fn bind_contract(&mut self, binding: RuntimeContractBinding) -> bool {
        self.contract_binding = Some(binding.clone());
        self.try_warm_start_for_binding(&binding)
    }

    /// Attempt zero-step warm start from `.blaze/plans.json` for `binding`.
    pub(crate) fn try_warm_start_for_binding(&mut self, binding: &RuntimeContractBinding) -> bool {
        if !self.cache_config.enabled {
            return false;
        }
        let current = binding.into_contract(Some(INITIAL_DRIFT_HORIZON), Duration::ZERO);
        match lookup_cached_plan(&self.cache_config.path, &binding.workload_key, &current) {
            CacheLookup::Hit(entry) => {
                self.restore_cached_entry(*entry);
                true
            }
            CacheLookup::Invalidated(reason) => {
                self.tracer.emit_cache_invalidated(&reason.describe());
                false
            }
            CacheLookup::Corrupted(why) => {
                self.tracer.emit_cache_invalidated(&why);
                false
            }
            CacheLookup::Miss => false,
        }
    }

    fn restore_cached_entry(&mut self, entry: CachedPlanEntry) {
        // Stop discovery recording armed at hook installation so settled
        // warm-started runs pay zero merge-recording overhead.
        let _ = control::take_recorded_merges();

        let control = entry.control.to_control();
        let baseline = Candidate {
            id: 0,
            kind: CandidateKind::FullFusion,
            control: PlanControl::VetoMerges(Vec::new()),
        };
        let is_baseline = matches!(&control, PlanControl::VetoMerges(c) if c.is_empty());
        let mut candidates = vec![baseline];
        let winner_idx = if is_baseline {
            0
        } else {
            let kind = match &control {
                PlanControl::DisableFusion => CandidateKind::NoFusion,
                PlanControl::VetoMerges(_) => CandidateKind::Intermediate,
            };
            candidates.push(Candidate {
                id: 1,
                kind,
                control: control.clone(),
            });
            1
        };

        // Restore the fastest runner-up candidate for accurate 2-arm drift checks.
        let (drift_pair, drift_baseline_ms) = if let (Some(ru_ctrl), Some(ru_ms)) =
            (entry.runner_up_control, entry.runner_up_mean_ms)
        {
            let ru_plan = ru_ctrl.to_control();
            if ru_plan == control {
                (None, None)
            } else if matches!(&ru_plan, PlanControl::VetoMerges(c) if c.is_empty()) {
                (Some((winner_idx, 0)), Some((entry.winner_mean_ms, ru_ms)))
            } else {
                let ru_idx = candidates.len();
                let kind = match &ru_plan {
                    PlanControl::DisableFusion => CandidateKind::NoFusion,
                    PlanControl::VetoMerges(_) => CandidateKind::Intermediate,
                };
                candidates.push(Candidate {
                    id: ru_idx,
                    kind,
                    control: ru_plan,
                });
                (
                    Some((winner_idx, ru_idx)),
                    Some((entry.winner_mean_ms, ru_ms)),
                )
            }
        } else if candidates.len() >= 2 {
            (
                Some((winner_idx, 0)),
                Some((entry.winner_mean_ms, entry.baseline_mean_ms)),
            )
        } else {
            (None, None)
        };

        self.discovered_merges = entry.discovered_merges;
        self.candidates = candidates;
        self.samples = vec![Vec::new(); self.candidates.len()];
        self.dropped = vec![None; self.candidates.len()];
        self.observed_signatures = vec![None; self.candidates.len()];
        self.winner = Some(winner_idx);
        self.drift_pair = drift_pair;
        self.drift_baseline_ms = drift_baseline_ms;
        self.stock_baseline_ms = Some(entry.baseline_mean_ms);
        self.settled_baseline_ms = Some(entry.baseline_mean_ms);
        self.settled_winner_ms = Some(entry.winner_mean_ms);
        self.settled_sigma = None;
        self.sampling_steps_paid = 0;
        self.sampling_elapsed_ms = 0.0;
        self.restored_from_cache = true;
        self.status = PlannerStatus::Settled;
        self.drift = DriftTracker::new(
            entry
                .contract
                .recheck_after_steps
                .unwrap_or(INITIAL_DRIFT_HORIZON),
        );
        self.equivalence = match entry.equivalence {
            CachedEquivalenceVerdict::Vacuous => EquivalenceState::Vacuous,
            CachedEquivalenceVerdict::BitIdentical => EquivalenceState::Judged {
                verdict: EquivalenceVerdict::BitIdentical,
                plans_observed_distinct: true,
                winner_dispatches: 0,
                reference_dispatches: 0,
            },
            CachedEquivalenceVerdict::WithinRounding { worst_relative } => {
                EquivalenceState::Judged {
                    verdict: EquivalenceVerdict::WithinRounding { worst_relative },
                    plans_observed_distinct: true,
                    winner_dispatches: 0,
                    reference_dispatches: 0,
                }
            }
        };

        apply_plan_control(&control);
        self.active = winner_idx;
        self.executions_on_active = 0;
        self.last_fired = None;
        self.tracer.emit_cache_hit(
            &entry.workload_key,
            self.candidates[winner_idx].kind.label(),
            entry.winner_mean_ms,
            entry.baseline_mean_ms,
        );
    }

    /// Persist the settled choice to `.blaze/plans.json` when caching is enabled
    /// and an explicit [`RuntimeContractBinding`] establishes full shape and device identity.
    ///
    /// Called immediately for `Vacuous` (baseline) settles, and only *after*
    /// demonstrably distinct equivalence acceptance for non-baseline winners.
    pub(crate) fn persist_settled_plan(&self, equivalence: CachedEquivalenceVerdict) {
        if !self.cache_config.enabled {
            return;
        }
        let Some(binding) = self.contract_binding.as_ref() else {
            return;
        };
        let Some(winner_idx) = self.winner else {
            return;
        };
        let Some(winner) = self.candidates.get(winner_idx) else {
            return;
        };
        let (runner_up_control, runner_up_mean_ms) = match (self.drift_pair, self.drift_baseline_ms)
        {
            (Some((_, ru_idx)), Some((_, ru_ms))) => (
                self.candidates
                    .get(ru_idx)
                    .map(|c| CachedPlanControl::from_control(&c.control)),
                Some(ru_ms),
            ),
            _ => (None, None),
        };
        let selection_cost = Duration::from_secs_f64((self.sampling_elapsed_ms / 1e3).max(0.0));
        let contract = binding.into_contract(Some(self.drift.next_check_at()), selection_cost);
        let entry = CachedPlanEntry {
            workload_key: binding.workload_key.clone(),
            contract: StoredContract::from_validity(&contract),
            discovered_merges: self.discovered_merges.clone(),
            control: CachedPlanControl::from_control(&winner.control),
            winner_mean_ms: self.settled_winner_ms.unwrap_or(0.0),
            baseline_mean_ms: self.settled_baseline_ms.unwrap_or(0.0),
            runner_up_control,
            runner_up_mean_ms,
            equivalence,
        };
        let _ = save_cached_plan(&self.cache_config.path, entry);
    }

    /// Purge the persisted cache entry for this workload when drift rejects it
    /// or verification fails.
    pub(crate) fn invalidate_persisted_plan(&self) {
        if !self.cache_config.enabled {
            return;
        }
        if let Some(binding) = self.contract_binding.as_ref() {
            let _ = invalidate_cached_plan(&self.cache_config.path, &binding.workload_key);
        }
    }

    /// Give up on selection and restore Burn's default greedy fusion plan.
    pub(crate) fn fall_back(&mut self, why: impl Into<String>) {
        let reason = why.into();
        if self.restored_from_cache {
            self.invalidate_persisted_plan();
        }
        restore_stock_plan_control();
        self.fallback_reason = Some(reason.clone());
        self.status = PlannerStatus::FellBack;
        self.drift_recheck = false;
        self.tracer.emit_fallback(&reason);
    }

    /// Put `candidates[index]` into force in Burn and reset the active step clock.
    pub(crate) fn apply(&mut self, index: usize) {
        let Some(candidate) = self.candidates.get(index) else {
            self.fall_back("candidate index out of range");
            return;
        };
        let control_to_apply = candidate.control.clone();
        apply_plan_control(&control_to_apply);

        // During pilot pass 0, arm merge & dispatch recording so we observe
        // what Burn actually executed before paying full sampling passes (#1).
        if self.status == PlannerStatus::Sampling
            && self.pass == 0
            && !self.drift_recheck
            && self
                .observed_signatures
                .get(index)
                .is_some_and(Option::is_none)
        {
            control::start_recording_merges();
        }

        self.executions_on_active = 0;
        self.active = index;
        // Restart the clock after switching so cache re-exploration is not
        // charged to the incoming candidate.
        self.last_fired = None;
    }

    /// One-line description of the planner's choice and verification standing.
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
                    "chose {} — {} · {}{}",
                    c.kind.label(),
                    c.render_clusters(&self.discovered_merges),
                    self.describe_equivalence(),
                    if self.restored_from_cache {
                        " (cached)"
                    } else {
                        ""
                    }
                ),
                None => "settled on an unknown candidate".into(),
            },
            (status, _) => format!("{status:?}"),
        }
    }

    pub(crate) fn describe_equivalence(&self) -> String {
        match &self.equivalence {
            EquivalenceState::Unverified => "equivalence unverified — no probe supplied".into(),
            EquivalenceState::Vacuous => "equivalence vacuous — this is the reference".into(),
            EquivalenceState::Judged {
                verdict,
                plans_observed_distinct,
                ..
            } => match (verdict.is_acceptable(), plans_observed_distinct) {
                (true, true) => format!("equivalence verified, {}", verdict.describe()),
                (true, false) => format!(
                    "equivalence inconclusive, {} — but both probes dispatched \
                     identically, so the plans were never observed to differ",
                    verdict.describe()
                ),
                (false, _) => format!("equivalence FAILED, {}", verdict.describe()),
            },
        }
    }
}
