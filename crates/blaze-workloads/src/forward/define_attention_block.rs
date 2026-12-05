//! Nested matmuls around a reduction — and the workload that produced this
//! project's headline result.
//!
//! # Why this specific shape
//!
//! The justification here is a **reduce-then-broadcast boundary sitting
//! between two matmuls**, which is Blaze's own measured result plus AStitch
//! (ASPLOS '22) naming the pattern, rather than any claim about graph
//! networks. Attention has exactly that structure and is far better supported
//! by Burn than a graph network would be:
//!
//! **A retracted claim, recorded so it is not revived.** Until 2026-08-24 this
//! comment justified the shape by reporting that GCN and GraphSAGE lose
//! performance under full fusion because of nested matrix multiplications,
//! with partial fusion staying better for them. That claim is a search-engine
//! confabulation and the primary source it was attributed to says the
//! opposite: FuseFlow (ASPLOS '26), read as a full PDF, shows in its own
//! Figure 4b that its maximal-fusion configuration wins 2.63× on GCN — and it
//! targets reconfigurable dataflow hardware rather than GPUs, so it could not
//! have supported a GPU claim in either direction. No GPU-specific paper
//! measuring GNN fusion regression was found either way. The measured result
//! below is untouched by this: what changed is the literature justification
//! for *why* the win happens, never the win.
//!
//! ```text
//!   Q @ Kᵀ  ──▶  scale  ──▶  softmax  ──▶  @ V
//!      │           │            │           │
//!    matmul    elementwise   REDUCTION    matmul
//!                             (max, exp, sum, divide —
//!                              needs every element of a row
//!                              before it can emit any of them)
//! ```
//!
//! The softmax is the interesting part and the reason this is not just another
//! matmul stack. A reduction is the hardest legal fusion boundary: it cannot
//! emit its first output until it has consumed its last input, so fusing
//! *across* it forces the whole intermediate to be held live. That is the
//! textbook place for register pressure to bite, and therefore the textbook
//! place for an interior optimum to exist.
//!
//! # The graph
//!
//! ```text
//!            input [batch, seq, dim]
//!                    │
//!         ┌──────────┼──────────┐
//!         ▼          ▼          ▼
//!      Q proj     K proj     V proj        3 matmuls, independent
//!         │          │          │          → a JOIN point the planner
//!         └────┬─────┘          │            must decide how to cut
//!              ▼                │
//!          Q @ Kᵀ               │          matmul, [batch, seq, seq]
//!              │                │
//!              ▼                │
//!           × scale             │          elementwise
//!              │                │
//!              ▼                │
//!          softmax              │          REDUCTION over the last axis
//!              │                │
//!              └────────┬───────┘
//!                       ▼
//!                   attn @ V                matmul
//!                       │
//!                       ▼
//!                   out proj                matmul
//!                       │
//!                       ▼
//!              output [batch, seq, dim]
//! ```
//!
//! The `[batch, seq, seq]` attention matrix is the largest intermediate in the
//! block and grows quadratically with sequence length. Whether it is worth
//! keeping in registers is precisely the shape-dependent question Burn's cost
//! model cannot ask, because it counts operations rather than bytes.

use burn::nn::{Linear, LinearConfig};
use burn::prelude::*;
use burn::tensor::activation::softmax;

#[derive(Debug, Clone)]
pub struct AttentionBlockShape {
    pub batch: usize,
    pub seq: usize,
    pub dim: usize,
    /// Stacked blocks. Depth multiplies the number of reduction boundaries,
    /// which is what the plan space is made of here.
    pub depth: usize,
}

impl Default for AttentionBlockShape {
    fn default() -> Self {
        Self {
            batch: 8,
            seq: 256,
            dim: 256,
            depth: 4,
        }
    }
}

impl AttentionBlockShape {
    pub fn describe(&self) -> String {
        format!(
            "[{}x{}x{}] -> (QKᵀ, scale, softmax, @V, proj) x{}",
            self.batch, self.seq, self.dim, self.depth
        )
    }

    pub fn op_count(&self) -> usize {
        // per block: 3 projections, 1 QK matmul, scale, softmax (~4 ops),
        // 1 attn@V matmul, 1 output projection
        self.depth * 11
    }

    pub fn init(&self, device: &Device) -> AttentionStack {
        AttentionStack {
            blocks: (0..self.depth)
                .map(|_| AttentionBlock {
                    query: LinearConfig::new(self.dim, self.dim).init(device),
                    key: LinearConfig::new(self.dim, self.dim).init(device),
                    value: LinearConfig::new(self.dim, self.dim).init(device),
                    output: LinearConfig::new(self.dim, self.dim).init(device),
                })
                .collect(),
            scale: 1.0 / (self.dim as f32).sqrt(),
        }
    }
}

pub struct AttentionBlock {
    query: Linear,
    key: Linear,
    value: Linear,
    output: Linear,
}

pub struct AttentionStack {
    blocks: Vec<AttentionBlock>,
    scale: f32,
}

impl AttentionStack {
    pub fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let mut y = x;
        for block in &self.blocks {
            let q = block.query.forward(y.clone());
            let k = block.key.forward(y.clone());
            let v = block.value.forward(y.clone());

            // [batch, seq, dim] @ [batch, dim, seq] -> [batch, seq, seq]
            let scores = q.matmul(k.swap_dims(1, 2)) * self.scale;
            // Reduction over the final axis — the hard fusion boundary.
            let weights = softmax(scores, 2);
            let attended = weights.matmul(v);

            y = block.output.forward(attended);
        }
        y
    }
}
