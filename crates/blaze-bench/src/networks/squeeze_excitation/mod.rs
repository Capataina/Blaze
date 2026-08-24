//! Squeeze-and-Excitation — reduce-then-broadcast, in convolutional clothing.
//!
//! Built to test whether attention's interior optimum is a property of
//! *attention* or a property of the **reduction sitting inside a fusable
//! chain**. SE's global average pool is that same boundary: it collapses every
//! spatial position to one number per channel, and the excite multiplies it
//! straight back out. If the mechanism is what produced the 4.2%, this graph
//! should show an interior optimum too, with no matmul in sight.
//!
//! **Not classified.** This family is built and smoke-tested only; no fusion
//! measurement has been run on it, and nothing here belongs in the result
//! matrix. The 2026-08-24 research packet grades the underlying claim
//! "speculative but mechanistically strong" — inference from this project's
//! own attention result plus AStitch's pattern taxonomy, with no paper found
//! that measures SE fusion partitions either way.

pub mod define_squeeze_excitation_block;
pub use define_squeeze_excitation_block::{SqueezeExcitationShape, SqueezeExcitationStack};
