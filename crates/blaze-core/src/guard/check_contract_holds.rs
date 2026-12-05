//! The cheap test that decides reuse.
//!
//! Runs on every execution, so it does string and integer comparisons and
//! nothing else. If this were expensive it would eat the saving it exists to
//! protect.
//!
//! The result names *which* condition failed rather than returning a bool. A
//! guard that reports only "invalid" cannot be tuned, and cannot distinguish a
//! workload that genuinely reshapes every batch — where adaptive selection may
//! be the wrong tool entirely — from one that tripped a revision check once.

use super::define_validity_contract::ValidityContract;

#[derive(Debug, Clone, PartialEq)]
pub enum ContractCheck {
    /// Reuse the plan.
    Holds,
    /// Re-open selection, for this reason.
    Broken(BreakReason),
    /// Conditions hold, but the drift interval has elapsed: re-check the winner
    /// against the runner-up rather than re-running the whole space.
    RecheckDue,
}

#[derive(Debug, Clone, PartialEq)]
pub enum BreakReason {
    /// The single most common cause, and the one with hard evidence behind it:
    /// the same MLP wants full fusion at width 1024 and none at 1025.
    ShapeChanged {
        was: String,
        now: String,
    },
    DeviceChanged {
        was: String,
        now: String,
    },
    FrameworkRevisionChanged,
    PlannerRevisionChanged,
}

impl BreakReason {
    pub fn describe(&self) -> String {
        match self {
            BreakReason::ShapeChanged { was, now } => {
                format!("shape changed {was} → {now}; a plan does not transfer across shapes")
            }
            BreakReason::DeviceChanged { was, now } => {
                format!("device changed {was} → {now}")
            }
            BreakReason::FrameworkRevisionChanged => {
                "framework revision changed; fusion behaviour may differ entirely".into()
            }
            BreakReason::PlannerRevisionChanged => {
                "planner revision changed; the cached plan may not be expressible".into()
            }
        }
    }
}

/// Compare a stored contract against current conditions.
///
/// Ordering is deliberate: the conditions that make a cached plan *meaningless*
/// are checked before the one that merely makes it *stale*. A revision change
/// should not be reported as a drift re-check.
pub fn check(stored: &ValidityContract, current: &ValidityContract) -> ContractCheck {
    if stored.framework_revision != current.framework_revision {
        return ContractCheck::Broken(BreakReason::FrameworkRevisionChanged);
    }
    if stored.planner_revision != current.planner_revision {
        return ContractCheck::Broken(BreakReason::PlannerRevisionChanged);
    }
    if stored.device != current.device {
        return ContractCheck::Broken(BreakReason::DeviceChanged {
            was: stored.device.describe(),
            now: current.device.describe(),
        });
    }
    if stored.shape != current.shape {
        return ContractCheck::Broken(BreakReason::ShapeChanged {
            was: stored.shape.describe(),
            now: current.shape.describe(),
        });
    }
    if let Some(after) = stored.recheck_after_steps
        && current.steps_since_selection >= after
    {
        return ContractCheck::RecheckDue;
    }
    ContractCheck::Holds
}

#[cfg(test)]
mod tests {
    use super::super::define_validity_contract::{DeviceIdentity, WorkloadShape};
    use super::*;
    use std::time::Duration;

    fn contract(width: usize, steps: u64) -> ValidityContract {
        ValidityContract {
            shape: WorkloadShape {
                dims: vec![256, width],
                dtype: "f32".into(),
            },
            device: DeviceIdentity {
                backend: "metal".into(),
                device: "default".into(),
            },
            framework_revision: "2c06be35".into(),
            planner_revision: "blaze-1".into(),
            steps_since_selection: steps,
            recheck_after_steps: Some(500),
            selection_cost: Duration::from_millis(600),
        }
    }

    #[test]
    fn one_unit_of_width_breaks_the_contract() {
        // Not a contrived case: 1024 wants full fusion, 1025 wants none, and
        // the gap between those answers is 25 percentage points.
        let stored = contract(1024, 0);
        let current = contract(1025, 0);
        assert!(matches!(
            check(&stored, &current),
            ContractCheck::Broken(BreakReason::ShapeChanged { .. })
        ));
    }

    #[test]
    fn identical_conditions_hold() {
        assert_eq!(
            check(&contract(1024, 10), &contract(1024, 10)),
            ContractCheck::Holds
        );
    }

    #[test]
    fn drift_interval_triggers_a_recheck_not_a_break() {
        let stored = contract(1024, 0);
        let current = contract(1024, 500);
        assert_eq!(check(&stored, &current), ContractCheck::RecheckDue);
    }

    #[test]
    fn a_revision_change_outranks_a_due_recheck() {
        let stored = contract(1024, 0);
        let mut current = contract(1024, 9999);
        current.framework_revision = "deadbeef".into();
        assert!(matches!(
            check(&stored, &current),
            ContractCheck::Broken(BreakReason::FrameworkRevisionChanged)
        ));
    }
}
