//! GroupNorm towers — normalisation statistics computed live in the graph.
//!
//! The second reduce-then-broadcast candidate, and the one with a named source:
//! AStitch (ASPLOS '22) identifies this pattern as one of exactly two that
//! production compilers mishandle, failing it in both directions — redundant
//! recomputation, or refusal to fuse — which is a claim that neither endpoint
//! is right.
//!
//! The statistics are hand-rolled rather than taken from `nn::BatchNorm`, and
//! that is the whole point of the file rather than an implementation detail: a
//! normalisation layer in inference mode reads stored running statistics and
//! never reduces at all, which would delete the fusion boundary this workload
//! exists to pose while still producing perfectly plausible timings.
//!
//! **Not classified.** Built and smoke-tested only; no fusion measurement has
//! been run on it, and nothing here belongs in the result matrix. The packet's
//! caveat travels with the citation: AStitch frames the pattern as a codegen
//! defect and never tests whether a *measured* partition beats a compiler's
//! best static choice.

pub mod define_group_norm_tower;
pub use define_group_norm_tower::{GroupNormTower, GroupNormTowerShape};
