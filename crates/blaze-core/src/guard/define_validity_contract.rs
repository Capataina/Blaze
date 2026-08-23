//! What a measured choice depended on.
//!
//! Every field is here because changing it can change which plan is fastest,
//! and most of them are backed by a measurement rather than a guess.

use std::time::Duration;

/// The tensor shape a plan was chosen for.
///
/// Shape is the sharpest condition of all, and the evidence is stark: the same
/// residual MLP wants **full fusion at width 1024** (+6.75%) and **no fusion at
/// width 1025** (−19%). One unit apart, opposite answers. Alignment and
/// vectorisation assumptions turn over at those boundaries, and the autotune
/// cache buckets dimensions to powers of a base, so a plan chosen at one width
/// carries no information about its neighbour.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkloadShape {
    pub dims: Vec<usize>,
    pub dtype: String,
}

impl WorkloadShape {
    pub fn describe(&self) -> String {
        format!(
            "[{}] {}",
            self.dims
                .iter()
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join("×"),
            self.dtype
        )
    }
}

/// The device a plan was measured on.
///
/// Kept as a string rather than an enum on purpose: the point of the field is
/// that a plan measured on one device says nothing about another, and an enum
/// would need extending every time a backend appears — turning a data mismatch
/// into a compile error in the wrong crate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceIdentity {
    pub backend: String,
    pub device: String,
}

impl DeviceIdentity {
    pub fn describe(&self) -> String {
        format!("{} / {}", self.backend, self.device)
    }
}

/// The conditions under which a selected plan stays valid.
#[derive(Debug, Clone)]
pub struct ValidityContract {
    pub shape: WorkloadShape,
    pub device: DeviceIdentity,
    /// The framework revision the plan was measured against. Burn moves fast in
    /// the fusion code specifically — a search-engine refactor shipped shortly
    /// before this work began — so a revision change invalidates everything.
    pub framework_revision: String,
    /// The Blaze patch revision. A change here alters the very mechanism that
    /// produces partitions, so a cached plan may not even be expressible.
    pub planner_revision: String,
    /// Executions since selection, which is the drift condition.
    pub steps_since_selection: u64,
    /// Re-check after this many steps. `None` disables drift checking, which is
    /// only appropriate once drift has been *measured* to be absent on the
    /// workload rather than assumed.
    pub recheck_after_steps: Option<u64>,
    /// What selection cost, so the reuse decision can be priced.
    pub selection_cost: Duration,
}

impl ValidityContract {
    /// The saving that would be forfeited by re-selecting now. Lets a caller
    /// decide whether a marginal condition is worth honouring: re-selecting a
    /// plan worth 0.5% on a run about to end is spending more than it saves.
    pub fn cost_of_reselection(&self) -> Duration {
        self.selection_cost
    }

    pub fn describe(&self) -> String {
        format!(
            "shape {} · device {} · framework {} · planner {} · {} steps",
            self.shape.describe(),
            self.device.describe(),
            short(&self.framework_revision),
            short(&self.planner_revision),
            self.steps_since_selection
        )
    }
}

fn short(rev: &str) -> String {
    rev.chars().take(8).collect()
}
