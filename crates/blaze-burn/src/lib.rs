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
/// The plan space is not a parameter. It is *discovered* from the merges Burn
/// accepts while running the application's own first steps, because guessing
/// where a graph's decision points are has been measured to produce five
/// "different" plans that were the same plan.
///
/// # Verifying the choice, which is one optional call
///
/// Selection is complete on its own; correctness is opt-in and its absence is
/// reported rather than assumed away. An application that wants the numerical
/// gate polls after each synchronisation and hands in a probe:
///
/// ```ignore
/// use blaze_burn::drive_selection_on_live_steps as planner;
///
/// if planner::settled_choice_needs_verification() {
///     let mut probe = || {
///         let (values, row_len) = my_model.forward_and_read();
///         blaze_core::OutputFingerprint::of(&values, row_len)
///     };
///     planner::verify_settled_choice(&mut probe);
/// }
/// ```
///
/// The probe runs one forward pass and fingerprints its output. It is called
/// twice — once under the chosen plan, once under Burn's own — and a plan that
/// changes the answer is abandoned permanently rather than kept with a warning.
///
/// Supply no probe and selection still runs; `describe_choice` then says the
/// choice is unverified, because a check that did not run is not a check that
/// passed.
pub fn engage_if_configured() -> bool {
    if !adaptive_requested() {
        return false;
    }
    drive_selection_on_live_steps::install()
}
