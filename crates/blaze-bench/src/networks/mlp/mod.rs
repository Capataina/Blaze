//! Residual feed-forward stacks — the common case, and the calibration workload.
//!
//! Matmul-dominated, which turned out to be why its plan space is flat: all 32
//! of its legal partitions landed within 2% of each other. Matmuls are
//! compute-bound and already autotuned, so the fusion decision argues over a
//! small slice of the runtime.
//!
//! It earns its place anyway, because it produced the sharpest single result in
//! the project: the same stack wants full fusion at width 1024 and loses 19% to
//! it at width 1025. One unit apart, opposite answers.

pub mod define_residual_feedforward_stack;
pub use define_residual_feedforward_stack::{ResidualStack, ResidualStackShape};
