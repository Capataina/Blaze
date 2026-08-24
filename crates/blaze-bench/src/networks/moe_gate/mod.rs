//! Dense mixture-of-experts gate blocks — the first family here to pose a
//! branch.
//!
//! Two ingredients at once, and the second is the reason it exists. It is a
//! **matmul-sandwiched softmax outside attention**, which tests whether
//! attention's interior optimum is a property of attention or of the boundary.
//! And it poses **fan-out topology**, which nothing measured so far does: one gate output
//! feeding several independently-fusable expert chains that rejoin at a
//! weighted sum. Every other network here is a straight line or a straight
//! line with a residual around it.
//!
//! The mixture is **dense** — every expert runs on every token, no top-k and
//! no routing — because data-dependent dispatch would let the operation graph
//! vary from step to step, and the whole method rests on the graph being fixed.
//! The reasoning is in `define_moe_gate_block`'s own doc comment.
//!
//! Lineage: wave 2 research packet, candidate 3, category (c), graded
//! **medium-low** on the prediction and medium-high on being worth building.
//! The packet names its own gap rather than papering over it — no
//! fusion-plan-search paper was found studying MoE partition spaces at all;
//! the MoE literature it did find optimises routing and dispatch, which is a
//! different question from the block-merge one this project asks.
//!
//! **Unclassified.** Nothing here belongs in the result matrix until a fusion
//! measurement is taken, and the fusion-worth screen comes before any plan
//! comparison: if fused-versus-unfused is inside the noise band, this workload
//! cannot answer the question no matter what the planner does.

pub mod define_moe_gate_block;
pub use define_moe_gate_block::{MoeGateShape, MoeGateStack};
