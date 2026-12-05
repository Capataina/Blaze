//! blaze-burn — the adapter between `blaze-core` and Burn.
//!
//! Opt in through `burn.toml` with zero changes to model or training-loop code:
//!
//! ```toml
//! [fusion]
//! planner = "adaptive"
//! trace = "terminal"   # default when adaptive: live board on TTY, plain lines when piped
//! cache = "on"         # default when adaptive: contract-guarded reuse in .blaze/plans.json
//! ```
//!
//! Selection rides on live executions without a separate benchmark phase, and
//! every failure path (build error, numerical rejection, panic, corrupted cache)
//! falls back cleanly to Burn's default greedy fusion plan.

pub mod define_planner_state;
pub mod install_burn_plan_hook;
pub mod persist_plan_cache;
pub mod render_live_terminal_trace;
pub mod schedule_live_selection;
pub mod verify_settled_plan;

pub use burn_std::config::fusion::{CacheMode, TraceMode};
pub use define_planner_state::{
    AdaptivePlanner, EquivalenceState, PlannerStatus, VerificationOutcome,
};
pub use install_burn_plan_hook::{
    bind_runtime_contract, describe_choice, discovered_boundary_count,
    settled_choice_needs_verification, status, was_restored_from_cache,
};
pub use persist_plan_cache::{DEFAULT_CACHE_PATH, PlanCacheConfig, RuntimeContractBinding};
pub use verify_settled_plan::verify_settled_choice;

use burn_std::config::config;
use std::path::PathBuf;

/// Whether the loaded `burn.toml` configuration requested adaptive planning.
pub fn adaptive_requested() -> bool {
    config().fusion().planner.is_adaptive()
}

/// The terminal tracing mode configured under `[fusion].trace` in `burn.toml`.
///
/// Defaults to [`TraceMode::Terminal`] when `planner = "adaptive"`.
pub fn configured_trace_mode() -> TraceMode {
    config().fusion().trace
}

/// The on-disk plan cache settings configured under `[fusion]` in `burn.toml`.
pub fn configured_cache_config() -> PlanCacheConfig {
    let cfg = config();
    let fusion = cfg.fusion();
    PlanCacheConfig {
        enabled: fusion.cache.is_enabled(),
        path: fusion
            .cache_path
            .as_deref()
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(DEFAULT_CACHE_PATH)),
    }
}

/// Install the adaptive planner if `burn.toml` asks for it.
///
/// Returns whether the planner engaged. Safe and cheap to call unconditionally:
/// when `planner = "static"` (the default), this is a silent no-op.
pub fn engage_if_configured() -> bool {
    if !adaptive_requested() {
        return false;
    }
    install_burn_plan_hook::install_with_config(configured_trace_mode(), configured_cache_config())
}
