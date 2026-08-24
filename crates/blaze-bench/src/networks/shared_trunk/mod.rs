//! Shared-trunk fan-out blocks — the discriminator for `moe_gate/`'s win.
//!
//! This is the first family here built as a **control** rather than as a
//! candidate. It is `moe_gate/` with the gating softmax and the weighted join
//! deleted and nothing else changed: one reduction trunk, `heads`
//! independently-fusable consumer chains sharing that trunk as their producer,
//! and a plain unweighted sum where the MoE has `Σ gate[:, e:e+1] * out_e`.
//!
//! ```text
//!   moe_gate/       reduction + fan-out + GATING SOFTMAX + WEIGHTED join
//!   shared_trunk/   reduction + fan-out +      —         + UNWEIGHTED join
//! ```
//!
//! The MoE block measured an intermediate partition at −11.35%, the largest
//! interior margin in this project, and it poses two ingredients at once. This
//! family removes one of them so the other can be attributed. If an
//! intermediate still wins here, with a margin that still grows in the branch
//! count, the gate is ruled out and the fan-out is the mechanism.
//!
//! **What the batch-2 attribution work already established, and what it does
//! not.** Boundary ids are stream positions, so the MoE's winning cut `b2` is a
//! `Linear`'s bias-add epilogue rather than the gating reduction; and an
//! expert-count sweep found the margin *rising* with fan-out width (−6.87% at
//! E=2 through −11.43% at E=8), where a fixed-size gate would make it shrink.
//! Both point away from the gate. Neither removes it, and the plain residual
//! MLP shows that "many `Linear` layers in sequence" is not sufficient on its
//! own — so the suspected discriminator is the conjunction of a
//! `Linear`-epilogue seam with sibling branches sharing a producer, which is
//! what this file poses and what nothing else here poses ungated.
//!
//! Lineage: this folder's own build queue, item 5 — "Shared-trunk, two-head
//! fan-out (wave 4's #191469, independently converged on by wave 5's
//! compiler-source mining) — one reduction feeding two independently-fused
//! consumer chains: the only candidate testing the redundant-computation
//! mechanism rather than register pressure." It was skipped in batch 1 because
//! `moe_gate/` posed the fan-out question first; the MoE's win is exactly what
//! makes the ungated version worth building now, and for a different reason
//! than the queue originally gave it.
//!
//! The head count is a swept axis rather than a fixed two: the attribution
//! rests on how the margin *moves* with fan-out width, so a family that could
//! not vary it would settle nothing. `BLAZE_HEADS`, default 2.
//!
//! **Built, not yet classified.** Nothing here belongs in the result matrix
//! until a fusion measurement is taken, and the fusion-worth screen comes
//! before any plan comparison: if fused-versus-unfused is inside the noise
//! band, this workload cannot answer the question no matter what the planner
//! does.

pub mod define_shared_trunk_block;
pub use define_shared_trunk_block::{SharedTrunkShape, SharedTrunkStack};
