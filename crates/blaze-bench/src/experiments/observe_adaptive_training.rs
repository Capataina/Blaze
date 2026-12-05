//! Training observer connecting `blaze-workloads`'s training loop to `blaze-burn`.

use blaze_burn::{PlannerStatus, VerificationOutcome};
use blaze_core::OutputFingerprint;
use blaze_workloads::training::run_two_phase_training_loop::{
    PhaseSignals, TraceEvent, TrainingObserver,
};
use burn_fusion::blaze_plan_control as control;

pub struct AdaptivePlannerObserver {
    engaged: bool,
    forced_mask: Option<u64>,
    last_status: Option<PlannerStatus>,
    settled_at: Option<usize>,
    boundaries: Option<usize>,
    recording: bool,
    wants_structural_observation: bool,
    verdicts: Vec<(usize, VerificationOutcome)>,
}

impl AdaptivePlannerObserver {
    pub fn engage(forced_mask: Option<u64>, wants_structural_observation: bool) -> Self {
        Self {
            engaged: blaze_burn::engage_if_configured(),
            forced_mask,
            wants_structural_observation,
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
    fn before_first_step(&mut self) {
        if self.engaged {
            return;
        }
        if let Some(mask) = self.forced_mask {
            control::set_fusion_disabled(false);
            control::set_veto_mask(mask);
        }
        if self.wants_structural_observation {
            control::start_recording_merges();
            control::bump_plan_generation();
            self.recording = true;
        } else if self.forced_mask.is_some() {
            control::bump_plan_generation();
        }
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

        if blaze_burn::settled_choice_needs_verification() {
            let mut fingerprint = || {
                let (values, row_len) = probe();
                OutputFingerprint::of(&values, row_len)
            };
            let outcome = blaze_burn::verify_settled_choice(&mut fingerprint);
            events.push(TraceEvent::new("equivalence", format!("{outcome:?}")));
            self.verdicts.push((signals.step, outcome));
        }

        let status = blaze_burn::status();
        if status != self.last_status {
            if let Some(s) = status {
                events.push(TraceEvent::new("planner", format!("{s:?}")));
                if s == PlannerStatus::Settled && self.settled_at.is_none() {
                    self.settled_at = Some(signals.step);
                    if let Some(choice) = blaze_burn::describe_choice() {
                        events.push(TraceEvent::new("decision", choice));
                    }
                }
            }
            self.last_status = status;
        }

        if self.boundaries.is_none()
            && let Some(count) = blaze_burn::discovered_boundary_count()
        {
            self.boundaries = Some(count);
            events.push(TraceEvent::new(
                "boundaries",
                format!("{count} merge boundaries discovered under autodiff"),
            ));
        }

        events
    }

    fn phase_a_complete(&mut self, signals: &PhaseSignals) -> bool {
        if !self.engaged {
            return signals.stable;
        }
        match blaze_burn::status() {
            Some(PlannerStatus::Settled) => !blaze_burn::settled_choice_needs_verification(),
            Some(PlannerStatus::FellBack) => true,
            _ => false,
        }
    }

    fn summary_fields(&self) -> Vec<(String, String)> {
        let mut fields = vec![
            ("planner_engaged".into(), self.engaged.to_string()),
            (
                "forced_veto_mask_requested".into(),
                self.forced_mask
                    .map(|m| format!("{m:#x}"))
                    .unwrap_or_else(|| "none".into()),
            ),
            (
                "veto_mask_in_force".into(),
                format!("{:#x}", control::veto_mask()),
            ),
            (
                "veto_boundaries_in_force".into(),
                control::veto_boundaries_label(),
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
                blaze_burn::describe_choice().unwrap_or_else(|| "planner not installed".into()),
            ),
            ("equivalence".into(), self.equivalence_summary()),
        ];

        if self.recording {
            let (fused, unfused) = control::recorded_execution_counts();
            fields.push(("fused_kernels".into(), fused.to_string()));
            fields.push(("unfused_ops".into(), unfused.to_string()));

            let mut merges = control::take_recorded_merges();
            merges.sort_unstable();
            merges.dedup();
            let addressable = merges.iter().filter(|b| **b < 64).count();
            fields.push(("merge_boundaries_seen".into(), merges.len().to_string()));
            fields.push((
                "merge_boundaries_maskable".into(),
                format!(
                    "{addressable} of {} are below the mask's 64 ceiling",
                    merges.len()
                ),
            ));
            fields.push((
                "merge_boundaries".into(),
                merges
                    .iter()
                    .map(|b| b.to_string())
                    .collect::<Vec<_>>()
                    .join(" "),
            ));
        }
        if self.verdicts.len() > 1 {
            fields.push(("reverifications".into(), self.verdicts.len().to_string()));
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
            blaze_burn::describe_choice().unwrap_or_else(|| "not installed".into()),
            self.equivalence_summary()
        )
    }
}
