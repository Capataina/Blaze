//! The Blaze arm of the real training workloads.
//!
//! `training/` holds everything the two arms share — the models, the data, the
//! loop, the trace. This file is the half that only the patched build can have:
//! an observer that engages the adaptive planner, watches it decide, drives its
//! equivalence gate, and reports what it found.
//!
//! # Why the planner reaches the loop through an observer
//!
//! The loop is shared by source with `blaze-baseline`, which is compiled
//! against pristine Burn and cannot name `blaze_burn` or `blaze_core` at all.
//! So the loop knows only [`TrainingObserver`], and everything Blaze-specific
//! lives here. The stock arm passes `StockArmObserver`; the two binaries run
//! the same loop over the same models on the same batches, and the only
//! difference between them is which Burn they were built against — which is
//! exactly the variable being measured.
//!
//! # What this observer does per step
//!
//! ```text
//!   1. record a planner status transition, if one happened
//!   2. if the planner has settled on a plan of its own that no probe has
//!      judged, run the equivalence gate
//!   3. tell the loop whether the fee span is over
//! ```
//!
//! Step 2 is the one task 27 built and this is its first use on a workload with
//! a backward pass. The probe is the loop's, runs on frozen weights against a
//! fixed batch, and is deterministic by construction — none of the three models
//! carries dropout or any stochastic layer, which is the contract
//! `verify_settled_choice` documents and detects violations of.

use crate::training::run_hand_rolled_training_loop::{
    PhaseSignals, TraceEvent, TrainingObserver,
};
use blaze_burn::drive_selection_on_live_steps::{self as planner, VerificationOutcome};
use burn_fusion::blaze_plan_control as control;
use blaze_burn::PlannerStatus;
use blaze_core::OutputFingerprint;

pub struct AdaptivePlannerObserver {
    engaged: bool,
    /// A forced merge-veto mask, applied at startup with the planner off.
    forced_mask: Option<u64>,
    last_status: Option<PlannerStatus>,
    /// The step the planner first reported `Settled`. The fee's boundary, and
    /// the number the forecast arithmetic downstream needs most.
    settled_at: Option<usize>,
    boundaries: Option<usize>,
    /// Whether `before_first_step` armed the structural recording.
    recording: bool,
    /// Every verdict this run produced, with the step it landed at. A list
    /// rather than one value because a drift-triggered re-selection settles
    /// again and is re-verified, and each of those is its own claim.
    verdicts: Vec<(usize, VerificationOutcome)>,
}

impl AdaptivePlannerObserver {
    /// Engage the planner if `burn.toml` asks for it.
    ///
    /// Safe to call unconditionally: a configuration without
    /// `planner = "adaptive"` makes this a no-op, and the run then measures
    /// patched Burn on its own greedy plan — which is a legitimate arm rather
    /// than a failure, so it is reported rather than refused.
    pub fn engage(forced_mask: Option<u64>) -> Self {
        Self {
            engaged: blaze_burn::engage_if_configured(),
            forced_mask,
            last_status: None,
            settled_at: None,
            boundaries: None,
            recording: false,
            verdicts: Vec::new(),
        }
    }

    pub fn is_engaged(&self) -> bool {
        self.engaged
    }

    /// The equivalence line, phrased so that "not checked" and "checked and
    /// fine" cannot be read as the same thing.
    fn equivalence_summary(&self) -> String {
        match self.verdicts.last() {
            None if !self.engaged => "not applicable — the planner was never engaged".into(),
            None => "not exercised — the planner never settled on a plan of its own".into(),
            Some((step, outcome)) => match outcome {
                VerificationOutcome::Accepted {
                    verdict,
                    plans_observed_distinct: true,
                } => format!(
                    "verified at step {step} — {} against the framework's own plan, and the \
                     two plans were observed to execute differently",
                    verdict.describe()
                ),
                // The agreement is real and proves less than it looks: two
                // identical plans agree always. This project has produced three
                // controls that ran clean while changing nothing, so this case
                // is named rather than folded into a pass.
                VerificationOutcome::Accepted {
                    verdict,
                    plans_observed_distinct: false,
                } => format!(
                    "INCONCLUSIVE at step {step} — {}, but both probes dispatched identically, \
                     so the plans were never observed to differ",
                    verdict.describe()
                ),
                VerificationOutcome::Rejected(verdict) => format!(
                    "REJECTED at step {step} — {}. The winner was abandoned and the \
                     framework's plan is back in force.",
                    verdict.describe()
                ),
                VerificationOutcome::Failed(why) => {
                    format!("did not complete at step {step} — {why}")
                }
                VerificationOutcome::NothingToVerify => "nothing to verify".into(),
            },
        }
    }
}

impl TrainingObserver for AdaptivePlannerObserver {
    /// Force a plan, and arm the structural recording — both before anything
    /// has executed.
    ///
    /// # Why the mask goes on here rather than at any later point
    ///
    /// Burn caches the plan it chose for a graph and keeps serving it. Setting
    /// the mask without invalidating that cache changes nothing while appearing
    /// to work, which is the failure this project has produced three separate
    /// times — the stride veto, `max_blocks = 1`, and the in-process mask flip
    /// each ran clean while changing nothing. The generation bump is what makes
    /// the next execution reconsider, and it is the load-bearing half.
    ///
    /// # Why the recording is armed here and not at step 0
    ///
    /// Burn performs its main exploration *during* the first step. A recorder
    /// armed at the first hook firing starts just after the interesting part
    /// ended — measured on attention, that caught boundaries {2,3} of eight.
    /// `before_first_step` runs before any execution exists, which is the
    /// moment that matters.
    ///
    /// Only when the planner is **not** engaged. The planner drives the same
    /// controls, and two writers to one global mask is not a measurement.
    fn before_first_step(&mut self) {
        if self.engaged {
            return;
        }
        if let Some(mask) = self.forced_mask {
            control::set_fusion_disabled(false);
            control::set_veto_mask(mask);
        }
        // Armed even with no forced mask, because the counts it produces are
        // the observable that shows whether BLAZE_MAX_OPS_PER_KERNEL reached
        // this path at all. Counting is not timing: these are structural
        // totals, so they are safe to collect during a run whose durations
        // nobody intends to quote.
        control::start_recording_merges();
        control::bump_plan_generation();
        self.recording = true;
    }

    fn observe(
        &mut self,
        signals: &PhaseSignals,
        probe: &mut dyn FnMut() -> (Vec<f32>, usize),
    ) -> Vec<TraceEvent> {
        let mut events = Vec::new();
        if !self.engaged {
            return events;
        }

        // The gate. Polled every step rather than checked once, which is what
        // makes a re-selection after drift get re-verified for free: the
        // planner re-settles, the flag reopens, the next poll catches it. In
        // the settled case it is a relaxed read behind a mutex and costs
        // nothing worth measuring.
        if planner::settled_choice_needs_verification() {
            let mut fingerprint = || {
                let (values, row_len) = probe();
                OutputFingerprint::of(&values, row_len)
            };
            let outcome = planner::verify_settled_choice(&mut fingerprint);
            events.push(TraceEvent::new("equivalence", format!("{outcome:?}")));
            self.verdicts.push((signals.step, outcome));
        }

        let status = planner::status();
        if status != self.last_status {
            if let Some(s) = status {
                events.push(TraceEvent::new("planner", format!("{s:?}")));
                if s == PlannerStatus::Settled && self.settled_at.is_none() {
                    self.settled_at = Some(signals.step);
                    if let Some(choice) = planner::describe_choice() {
                        events.push(TraceEvent::new("decision", choice));
                    }
                }
            }
            self.last_status = status;
        }

        // Recorded the first time it is available rather than read at the end,
        // because a drift-triggered re-selection re-runs discovery and the
        // count that matters for the fee is the one selection actually raced.
        if self.boundaries.is_none() {
            if let Some(count) = planner::discovered_boundary_count() {
                self.boundaries = Some(count);
                events.push(TraceEvent::new(
                    "boundaries",
                    format!("{count} merge boundaries discovered under autodiff"),
                ));
            }
        }

        events
    }

    fn phase_a_complete(&mut self, _signals: &PhaseSignals) -> bool {
        // Not engaged: there is no fee to measure, so this arm behaves like a
        // stock one and warms up on step-time stability instead. Deciding
        // otherwise would make an un-engaged run wait for a settle that can
        // never arrive, and then report its cap as a fee.
        if !self.engaged {
            return _signals.stable;
        }
        match planner::status() {
            // Settled is not enough on its own: the equivalence gate has not
            // run yet at the moment the status flips, and its two probes are
            // part of what the fee pays for. Waiting for the flag to clear is
            // what puts them inside the fee rather than inside the window,
            // where they would show up as two anomalous steps.
            Some(PlannerStatus::Settled) => !planner::settled_choice_needs_verification(),
            // Fallback is a terminal state — Burn's own plan is in force and
            // nothing more will happen — so the fee is over.
            Some(PlannerStatus::FellBack) => true,
            _ => false,
        }
    }

    fn summary_fields(&self) -> Vec<(String, String)> {
        let mut fields = vec![
            ("planner_engaged".into(), self.engaged.to_string()),
            (
                "forced_veto_mask".into(),
                self.forced_mask
                    .map(|m| format!("{m:#x}"))
                    .unwrap_or_else(|| "none".into()),
            ),
            (
                "ops_per_kernel_cap".into(),
                std::env::var("BLAZE_MAX_OPS_PER_KERNEL").unwrap_or_else(|_| "none".into()),
            ),
            (
                "settle_step".into(),
                self.settled_at
                    .map(|s| s.to_string())
                    .unwrap_or_else(|| "none".into()),
            ),
            (
                "merge_boundaries".into(),
                self.boundaries
                    .map(|b| b.to_string())
                    .unwrap_or_else(|| "unknown".into()),
            ),
            (
                "decision".into(),
                planner::describe_choice().unwrap_or_else(|| "planner not installed".into()),
            ),
            ("equivalence".into(), self.equivalence_summary()),
        ];
        // The structural readout: fused kernels executed and operations that
        // ran unfused, over the whole run. This is what makes the ops-per-kernel
        // cap and the forced mask *observable without timing anything* — a cap
        // that binds closes fusers earlier, so the same work arrives as more and
        // smaller fused kernels, and the count moves whether or not the clock
        // does. It also distinguishes the two plans a merge count cannot:
        // "refuse every merge" and "do not fuse at all" both accept zero merges
        // while executing completely differently, and conflating them once cost
        // this project a 19% win it had already measured.
        if self.recording {
            let (fused, unfused) = control::recorded_execution_counts();
            fields.push(("fused_kernels".into(), fused.to_string()));
            fields.push(("unfused_ops".into(), unfused.to_string()));
        }
        if self.verdicts.len() > 1 {
            fields.push((
                "reverifications".into(),
                self.verdicts.len().to_string(),
            ));
        }
        fields
    }

    fn describe(&self) -> String {
        if !self.engaged {
            return "patched Burn, planner NOT engaged — burn.toml does not request adaptive"
                .into();
        }
        format!(
            "adaptive planner · {} · equivalence {}",
            planner::describe_choice().unwrap_or_else(|| "not installed".into()),
            self.equivalence_summary()
        )
    }
}
