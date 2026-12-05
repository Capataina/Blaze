//! Process-global Burn hook registration and thread-safe planner inspection.

use crate::define_planner_state::{AdaptivePlanner, PlannerStatus};
use crate::persist_plan_cache::{PlanCacheConfig, RuntimeContractBinding};
use burn_fusion::blaze_plan_control as control;
use burn_std::config::fusion::TraceMode;
use std::sync::Mutex;

static PLANNER: Mutex<Option<AdaptivePlanner>> = Mutex::new(None);

/// Register the live planner with Burn using the configured [`TraceMode`] and [`PlanCacheConfig`].
pub(crate) fn install_with_config(trace_mode: TraceMode, cache_config: PlanCacheConfig) -> bool {
    *PLANNER.lock().unwrap_or_else(|e| e.into_inner()) =
        Some(AdaptivePlanner::new_with_cache(trace_mode, cache_config));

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

/// Bind a [`RuntimeContractBinding`] to the installed planner and immediately
/// warm-start from `.blaze/plans.json` if the validity contract holds.
///
/// Returns `true` when a cached plan was applied in zero selection steps.
pub fn bind_runtime_contract(binding: RuntimeContractBinding) -> bool {
    with_planner(|p| p.bind_contract(binding)).unwrap_or(false)
}

/// Whether the installed planner warm-started directly from `.blaze/plans.json`.
pub fn was_restored_from_cache() -> bool {
    with_planner(|p| p.was_restored_from_cache()).unwrap_or(false)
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
