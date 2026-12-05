//! blaze-burn — the adapter between `blaze-core` and Burn.
//!
//! Opt in through `burn.toml` with zero changes to model or training-loop code:
//!
//! ```toml
//! [fusion]
//! planner = "adaptive"
//! trace = "terminal"   # default when adaptive: live board on TTY, plain lines when piped
//! ```
//!
//! Selection rides on live executions without a separate benchmark phase, and
//! every failure path (build error, numerical rejection, panic) falls back
//! permanently to Burn's default greedy fusion plan.

pub mod define_planner_state;
pub mod install_burn_plan_hook;
pub mod render_live_terminal_trace;
pub mod schedule_live_selection;
pub mod verify_settled_plan;

pub use burn_std::config::fusion::TraceMode;
pub use define_planner_state::{
    AdaptivePlanner, EquivalenceState, PlannerStatus, VerificationOutcome,
};
pub use install_burn_plan_hook::{
    describe_choice, discovered_boundary_count, settled_choice_needs_verification, status,
};
pub use verify_settled_plan::verify_settled_choice;

use burn_std::config::config;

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

/// Install the adaptive planner if `burn.toml` asks for it.
///
/// Returns whether the planner engaged. Safe and cheap to call unconditionally:
/// when `planner = "static"` (the default), this is a silent no-op.
pub fn engage_if_configured() -> bool {
    if !adaptive_requested() {
        return false;
    }
    install_burn_plan_hook::install_with_trace_mode(configured_trace_mode())
}
