//! Process-global Burn hook registration and thread-safe planner inspection.

use crate::define_planner_state::{AdaptivePlanner, PlannerStatus};
use burn_fusion::blaze_plan_control as control;
use burn_std::config::fusion::TraceMode;
use std::sync::Mutex;

static PLANNER: Mutex<Option<AdaptivePlanner>> = Mutex::new(None);

/// Register the live planner with Burn using the configured [`TraceMode`].
pub(crate) fn install_with_trace_mode(trace_mode: TraceMode) -> bool {
    *PLANNER.lock().unwrap_or_else(|e| e.into_inner()) = Some(AdaptivePlanner::new(trace_mode));

    // Armed before step 1 so Burn's initial exploration merges are captured.
    control::start_recording_merges();

    control::register_plan_hook(Box::new(|| {
        let mut guard = PLANNER.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(planner) = guard.as_mut() {
            planner.on_execution();
        }
    }))
}

#[cfg(test)]
pub(crate) fn install_for_test(planner: AdaptivePlanner) {
    *PLANNER.lock().unwrap_or_else(|e| e.into_inner()) = Some(planner);
}

/// Execute `f` against the installed planner, if any.
///
/// `f` must never invoke a GPU probe: the sync hook takes this same non-reentrant
/// mutex, so holding it across a probe would deadlock.
pub(crate) fn with_planner<T>(f: impl FnOnce(&mut AdaptivePlanner) -> T) -> Option<T> {
    let mut guard = PLANNER.lock().unwrap_or_else(|e| e.into_inner());
    guard.as_mut().map(f)
}

/// Inspect the planner's current lifecycle phase.
pub fn status() -> Option<PlannerStatus> {
    with_planner(|p| p.status())
}

/// One-line description of what the planner decided and whether it was verified.
pub fn describe_choice() -> Option<String> {
    with_planner(|p| p.describe_choice())
}

/// Number of distinct merge boundaries discovered once warm-up finishes.
pub fn discovered_boundary_count() -> Option<usize> {
    with_planner(|p| match p.status() {
        PlannerStatus::Discovering | PlannerStatus::Warming => None,
        _ => Some(p.discovered_merges.len()),
    })
    .flatten()
}

/// Whether the planner settled on a non-baseline plan awaiting a verification probe.
pub fn settled_choice_needs_verification() -> bool {
    with_planner(|p| p.needs_verification()).unwrap_or(false)
}
