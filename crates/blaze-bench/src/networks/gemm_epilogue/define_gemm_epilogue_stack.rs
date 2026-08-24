//! A shallow, matmul-dominated MLP with a fused elementwise epilogue —
//! Blaze's own deleted original workload, reconstructed as a permanent member
//! of the "no fusion wins" row.
//!
//! # Why this specific shape
//!
//! This project's first workload ever measured was `matmul -> relu -> matmul
//! -> relu -> matmul`: five operations, dominated by three large GEMMs with a
//! fused elementwise epilogue between them. It was removed once the project
//! realised it was the *wrong instrument* for the general question — a
//! five-operation chain has almost no legal partitions, so it could never show
//! an interior optimum, and it capped recoverable headroom at about 1% (see the
//! root `CLAUDE.md` decision record, "the first workload was too small to
//! answer the question").
//!
//! It was not, however, a wrong instrument for a *narrower* question: does
//! full fusion ever lose outright to no fusion at all? On exactly this shape,
//! at batch 1024 x width 512, it does — reproduced twice, at -21.31% and
//! -21.51% against a 1.30% noise band, and confirmed not to be an autotune
//! artefact (see the root `CLAUDE.md` decision record, "a 21.5% gap was found,
//! reproduced, and survived its confound"). That result has no permanent home
//! in the repertoire since the original file was deleted. This file is that
//! home.
//!
//! # The mechanism
//!
//! ```text
//!   matmul ──▶ relu ──▶ matmul ──▶ relu ──▶ matmul
//!     │                   │                   │
//!   large,               small,              large,
//!   vendor-tuned         fusable             vendor-tuned
//!   GEMM                 epilogue            GEMM
//! ```
//!
//! A hand-fused epilogue kernel that folds the `relu` into a GEMM's write-back
//! can be worse-tuned than the vendor GEMM it replaces, because a general
//! fusion engine is not the same instrument as a GEMM library that has been
//! autotuned for this exact shape. Colfax's CUTLASS notes make the general
//! form of the claim: "replacing cuBLAS for an individual GEMM may not always
//! be profitable" — cited by the 2026-08-24 research packet, which grades this
//! candidate **Medium** confidence and notes it "matches Blaze's own 21.5%
//! unfused win on the 5-op MLP @ batch 1024".
//!
//! # Deliberately matmul-dominated — that is the point, not a defect
//!
//! Every other family in this folder was built to have a *large* legal
//! partition space, because the project's central question needs a middle to
//! search. This one is built to have almost none, on purpose: it is a
//! calibration point at the opposite end from the elementwise chain, showing
//! what happens when fusion is asked to compete with a compute-bound,
//! vendor-tuned kernel rather than with raw memory traffic. Its small fusion
//! envelope is exactly the property that made it useless as this project's
//! *general-purpose* calibration workload and is exactly what makes it useful
//! here, as a standing instance of "no fusion wins".
//!
//! # Shape
//!
//! `depth` counts the number of `matmul -> relu` stages before a final
//! projecting matmul with no trailing activation. The default (`depth = 2`)
//! reproduces the original five-operation graph exactly: two fused
//! `matmul -> relu` stages, then one closing matmul.

use burn::nn::{Linear, LinearConfig, Relu};
use burn::prelude::*;

/// How the stack is shaped. Every field is an experiment variable.
#[derive(Debug, Clone)]
pub struct GemmEpilogueShape {
    pub batch: usize,
    /// Square matmul width — every stage is `width x width`, so this alone
    /// sets both the size of each GEMM and the size of the fusable elementwise
    /// epilogue between them.
    pub width: usize,
    /// Number of `matmul -> relu` stages before the closing matmul.
    /// `depth = 2` reproduces this project's original five-operation chain.
    pub depth: usize,
}

impl Default for GemmEpilogueShape {
    fn default() -> Self {
        // batch 1024 x width 512, depth 2: the exact shape that produced this
        // project's reproduced 21.5% unfused win.
        Self {
            batch: 1024,
            width: 512,
            depth: 2,
        }
    }
}

impl GemmEpilogueShape {
    pub fn describe(&self) -> String {
        format!(
            "[{}x{}] -> (matmul->relu) x{} -> matmul -> [{}x{}]",
            self.batch, self.width, self.depth, self.batch, self.width
        )
    }

    /// Operations per forward pass at the level Burn's fusion engine sees
    /// them. Reported so the (deliberately small) plan space is visible rather
    /// than implied.
    pub fn op_count(&self) -> usize {
        // per matmul+relu stage: matmul + bias add + relu = 3 ops.
        // the closing matmul: matmul + bias add = 2 ops.
        self.depth * 3 + 2
    }

    pub fn init(&self, device: &Device) -> GemmEpilogueStack {
        GemmEpilogueStack {
            blocks: (0..self.depth)
                .map(|_| GemmEpilogueBlock {
                    linear: LinearConfig::new(self.width, self.width).init(device),
                    activation: Relu::new(),
                })
                .collect(),
            final_layer: LinearConfig::new(self.width, self.width).init(device),
        }
    }
}

pub struct GemmEpilogueBlock {
    linear: Linear,
    activation: Relu,
}

pub struct GemmEpilogueStack {
    blocks: Vec<GemmEpilogueBlock>,
    final_layer: Linear,
}

impl GemmEpilogueStack {
    /// # Shapes
    ///   - input  `[batch, width]`
    ///   - output `[batch, width]`
    pub fn forward(&self, x: Tensor<2>) -> Tensor<2> {
        let mut y = x;
        for block in &self.blocks {
            y = block.activation.forward(block.linear.forward(y));
        }
        self.final_layer.forward(y)
    }
}
