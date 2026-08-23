//! Pure elementwise chains — no matmuls at all.
//!
//! Built to isolate fusion size as the only variable, after the MLP's
//! matmul dominance made its plan space uninformative. Memory-bound by
//! construction, which is where fusion's wins actually live: refusing to fuse
//! this chain costs 15x, the largest effect measured anywhere in the project.
//!
//! Its merge-level plan space is nearly empty — the whole chain fuses into one
//! block, so there is only one refusable merge. That is not a property of the
//! workload but of the control: subdividing a single block needs the
//! ops-per-kernel axis, not the merge axis.

pub mod define_elementwise_chain;
pub use define_elementwise_chain::{ElementwiseChain, ElementwiseChainShape};
