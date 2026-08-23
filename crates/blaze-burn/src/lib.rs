//! blaze-burn — the adapter between blaze-core and Burn.
//!
//! The user's side of this is one line:
//!
//! ```toml
//! [fusion]
//! planner = "adaptive"
//! ```
//!
//! Their device constructor, their network and their training loop are
//! untouched. Selection happens on live executions.
//!
//! # How selection runs without a separate benchmark phase
//!
//! Candidates are not evaluated by re-running a step. Each successive stretch
//! of executions runs under a different candidate, and every one of those is a
//! **real execution doing real work** — in training, a real training step that
//! updates weights like any other.
//!
//! That is what makes the cost small enough to ignore. The naive accounting is
//! selection cost divided by the per-step saving; the honest accounting is that
//! the only waste is the *penalty* of running some steps under a suboptimal
//! plan, which is roughly an order of magnitude less. On the measured attention
//! workload the naive figure is a break-even around fourteen seconds of
//! training and the honest one is under a second.
//!
//! # What it will never do
//!
//! Break a training run. Every failure path — a candidate that will not build,
//! a numerical rejection, an exhausted budget, a panic inside selection — falls
//! back to Burn's own greedy plan and records why. Adaptive mode is an
//! optimisation, and an optimisation that can take down a twelve-hour training
//! job is not worth 4%.

pub mod drive_selection_on_live_steps;

pub use drive_selection_on_live_steps::{AdaptivePlanner, PlannerStatus};

use burn_std::config::config;

/// Whether the loaded configuration asked for adaptive planning.
pub fn adaptive_requested() -> bool {
    config().fusion().planner.is_adaptive()
}

/// Install the adaptive planner if the configuration asks for it.
///
/// Returns whether it engaged. Safe and cheap to call unconditionally — a
/// configuration without `planner = "adaptive"` makes this a no-op, which is
/// what lets an application call it once at startup and forget about it.
///
/// The `candidates` closure supplies the plan space. It is a parameter rather
/// than something discovered here because discovery needs to *run the
/// workload*, and only the caller knows what running it means.
pub fn engage_if_configured() -> bool {
    if !adaptive_requested() {
        return false;
    }
    drive_selection_on_live_steps::install()
}
