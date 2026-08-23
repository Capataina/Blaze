//! Attention — nested matmuls around a reduction.
//!
//! The architecture the operator-fusion literature names as degrading under
//! full fusion, and the one that produced this project's headline result: an
//! intermediate partition beating BOTH endpoints by 4.2%, reproduced, at 7-17x
//! the noise band, and bit-identical to the framework's own pick.
//!
//! The softmax is why. A reduction cannot emit its first output until it has
//! consumed its last input, so fusing across it forces the whole
//! [batch, seq, seq] intermediate to stay live — the textbook place for
//! register pressure to bite, and where the win turned up.

pub mod define_attention_block;
pub use define_attention_block::{AttentionBlockShape, AttentionStack};
