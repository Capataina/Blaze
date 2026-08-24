//! Depthwise-separable convolution stack — two memory-bound stages
//! (depthwise 3x3, then pointwise 1x1) with nothing compute-bound to compete
//! against fusion.
//!
//! **Category (b) candidate — full fusion wins.** The 2026-08-24 research
//! packet grades the underlying claim "High — ACM 2024
//! (<https://dl.acm.org/doi/fullHtml/10.1145/3677333.3678153>)": both stages
//! are memory-bound, and fusing them deletes the depthwise stage's
//! intermediate tensor from memory traffic entirely rather than writing it out
//! and reading it back in. Where `squeeze_excitation/` and `group_norm/`
//! target the "intermediate wins" row, this targets the opposite endpoint,
//! giving "full fusion wins" a second member alongside the elementwise chain.
//!
//! **Not classified.** This family is built and smoke-tested only: it runs on
//! both arms and produces finite outputs. No fusion measurement has been taken
//! on it, and nothing here belongs in the result matrix until it does.

pub mod define_depthwise_separable_stack;
pub use define_depthwise_separable_stack::{DepthwiseSeparableShape, DepthwiseSeparableStack};
