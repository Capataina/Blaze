//! Planner state, tuning constants, and user-facing outcome descriptions.

use crate::render_live_terminal_trace::TerminalTraceRenderer;
use blaze_core::enumerate_partition_space::{Candidate, PlanControl};
use blaze_core::track_selection_drift::DriftTracker;
use blaze_core::{EquivalenceVerdict, SelectionBudget};
use burn_fusion::blaze_plan_control as control;
use burn_std::config::fusion::TraceMode;
use std::time::{Duration, Instant};

/// Training steps (hook synchronisations) each surviving candidate receives per full pass.
pub(crate) const EXECUTIONS_PER_CANDIDATE: u64 = 10;

/// Full rotated passes over surviving candidates before settling.
pub(crate) const SAMPLING_PASSES: u32 = 3;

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

/// Relative tolerance for the live equivalence gate, shared with `blaze-core`.
pub(crate) fn equivalence_rtol() -> f64 {
    SelectionBudget::runtime().equivalence_rtol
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
    /// Prevents looping the marginal-case head-to-head round.
    pub(crate) finalist_round: bool,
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
    pub(crate) tracer: TerminalTraceRenderer,
}

impl AdaptivePlanner {
    pub(crate) fn new(trace_mode: TraceMode) -> Self {
        Self {
            status: PlannerStatus::Discovering,
            candidates: Vec::new(),
            samples: Vec::new(),
            dropped: Vec::new(),
            finalist_round: false,
            warm_intervals: Vec::new(),
            round_base: Vec::new(),
            round_number: 1,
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
            sampling_steps_paid: 0,
            sampling_started_at: None,
            sampling_elapsed_ms: 0.0,
            stock_baseline_ms: None,
            settled_winner_ms: None,
            settled_baseline_ms: None,
            settled_sigma: None,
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

    /// Give up on selection and restore Burn's default greedy fusion plan.
    pub(crate) fn fall_back(&mut self, why: impl Into<String>) {
        let reason = why.into();
        control::set_veto_mask(0);
        control::set_fusion_disabled(false);
        control::bump_plan_generation();
        self.fallback_reason = Some(reason.clone());
        self.status = PlannerStatus::FellBack;
        self.tracer.emit_fallback(&reason);
    }

    /// Put `candidates[index]` into force in Burn and reset the active step clock.
    pub(crate) fn apply(&mut self, index: usize) {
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
