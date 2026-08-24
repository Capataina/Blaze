//! The architectures under test.
//!
//! One subfolder per architecture family, so the repertoire grows into
//! structure rather than into a flat list. Each family's `mod.rs` doc comment
//! describes what shape of fusion problem it exists to pose; the folder's
//! shared `CLAUDE.md` owns the argument for why these are one comparable set,
//! which is a thing no single family can state about itself.
//!
//! ```text
//!   mlp/                  elementwise chains after matmuls — the common case
//!   elementwise/          pure memory-bound chain, no matmuls at all
//!   attention/            nested matmuls around a reduction
//!   convolutional/        layout and spatial fusion
//!   squeeze_excitation/   reduce-then-broadcast without a matmul in sight
//!   group_norm/           live normalisation statistics — two chained reductions
//!   gemm_epilogue/        matmul-dominated, fusion has almost nothing to work with
//!   depthwise_separable/  two memory-bound conv stages, nothing compute-bound
//! ```
//!
//! **Three of those four were classified on 2026-08-24, and two of the three
//! falsified the prediction that put them here.** `squeeze_excitation/` and
//! `group_norm/` were built as *intermediate wins* candidates and both
//! measured **full fusion**, on both axes; `depthwise_separable/` measured
//! full fusion as predicted. `gemm_epilogue/` remains **unclassifiable** at
//! both shapes tried, because its fusion envelope sits inside its own noise
//! band — which is a result about the shape rather than an absence of one.
//!
//! The pattern behind the two falsifications is a fact about the framework:
//! Burn does not offer a merge decision at a reduce-then-broadcast boundary in
//! a convolutional graph. Attention discovers 5–8 cut points and the residual
//! MLP 2, while squeeze-excitation, the group-norm tower and depthwise-
//! separable each discover 1 and the CNN 0. A merge-axis sweep on a one-cut
//! graph compares two plans; it is not a search that came back empty, it is a
//! search with nowhere to go. Both were therefore re-run on the
//! ops-per-kernel axis before either verdict was taken.
//!
//! `networks/CLAUDE.md` owns that argument in full; the root `CLAUDE.md`'s
//! classification table owns every number behind these verdicts.
//!
//! These are chosen as **fusion topologies, not as models**. None trains to a
//! useful accuracy and none is tuned; the only properties that matter are the
//! shape of the operation graph the fusion engine sees, and that one definition
//! serves both the timing runs and the numerical check so the two cannot drift
//! apart.
//!
//! Measurement justifies the split. The value of fusion spans three orders of
//! magnitude across the founding four — refusing to fuse the elementwise chain
//! costs 15×, while insisting on fusing the MLP at width 1025 costs 19% — and
//! each family put its winner in a different place. A single architecture could not
//! have shown that, and a project that tested only one would have drawn a
//! confident wrong conclusion.

pub mod aligned_norm_gelu;
pub mod attention;
pub mod contrastive_head;
pub mod convolutional;
pub mod depthwise_separable;
pub mod elementwise;
pub mod gemm_epilogue;
pub mod group_norm;
pub mod layernorm_seam;
pub mod mlp;
pub mod moe_gate;
pub mod qk_rmsnorm;
pub mod squeeze_excitation;

pub use aligned_norm_gelu::AlignedNormGeluShape;
pub use attention::AttentionBlockShape;
pub use contrastive_head::ContrastiveHeadShape;
pub use convolutional::ConvolutionalNetworkShape;
pub use depthwise_separable::DepthwiseSeparableShape;
pub use elementwise::ElementwiseChainShape;
pub use gemm_epilogue::GemmEpilogueShape;
pub use group_norm::GroupNormTowerShape;
pub use layernorm_seam::LayerNormSeamShape;
pub use mlp::ResidualStackShape;
pub use moe_gate::MoeGateShape;
pub use qk_rmsnorm::QkRmsNormBlockShape;
pub use squeeze_excitation::SqueezeExcitationShape;

/// Which architecture a run is exercising.
///
/// A closed enum rather than a string so a typo is a compile error and the
/// registry cannot silently fall through to a default — an earlier version
/// matched on `&str` with a catch-all arm, and every unknown name quietly ran
/// the MLP instead of failing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Architecture {
    ResidualStack,
    ElementwiseChain,
    Attention,
    Convolutional,
    SqueezeExcitation,
    GroupNormTower,
    GemmEpilogue,
    DepthwiseSeparable,
    // Batch 1 of the evidence-matrix campaign, added 2026-08-24. Each one
    // isolates a different ingredient of the question attention's win left
    // open: is an interior optimum produced by the softmax *species*, by any
    // hard reduction sandwiched between fusable regions, by the *repetition*
    // of that sandwich down a stack, or by something attention alone has?
    LayerNormSeam,
    QkRmsNorm,
    ContrastiveHead,
    MoeGate,
    AlignedNormGelu,
}

impl Architecture {
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "mlp" | "residual" => Some(Architecture::ResidualStack),
            "chain" | "elementwise" => Some(Architecture::ElementwiseChain),
            "attention" => Some(Architecture::Attention),
            "cnn" | "convolutional" => Some(Architecture::Convolutional),
            "se" | "se_block" | "squeeze_excitation" => Some(Architecture::SqueezeExcitation),
            "gn" | "groupnorm" | "group_norm" => Some(Architecture::GroupNormTower),
            "gemm" | "gemm_epilogue" => Some(Architecture::GemmEpilogue),
            "dws" | "depthwise" | "depthwise_separable" => Some(Architecture::DepthwiseSeparable),
            "lnseam" | "layernorm_seam" => Some(Architecture::LayerNormSeam),
            "qk" | "qk_rmsnorm" => Some(Architecture::QkRmsNorm),
            "contrastive" | "contrastive_head" => Some(Architecture::ContrastiveHead),
            "moe" | "moe_gate" => Some(Architecture::MoeGate),
            "lngelu" | "aligned_norm_gelu" => Some(Architecture::AlignedNormGelu),
            _ => None,
        }
    }

    /// Every architecture, for anything that wants to iterate the repertoire.
    ///
    /// Deliberately NOT the set the `selection` branch reproduces — that branch
    /// checks the planner against conclusions v1 measured by hand, and only
    /// four architectures have been measured. An unclassified architecture
    /// appearing there would assert a result nobody has taken.
    pub fn all() -> [Architecture; 13] {
        [
            Architecture::ResidualStack,
            Architecture::ElementwiseChain,
            Architecture::Attention,
            Architecture::Convolutional,
            Architecture::SqueezeExcitation,
            Architecture::GroupNormTower,
            Architecture::GemmEpilogue,
            Architecture::DepthwiseSeparable,
            Architecture::LayerNormSeam,
            Architecture::QkRmsNorm,
            Architecture::ContrastiveHead,
            Architecture::MoeGate,
            Architecture::AlignedNormGelu,
        ]
    }

    pub fn name(&self) -> &'static str {
        match self {
            Architecture::ResidualStack => "mlp",
            Architecture::ElementwiseChain => "chain",
            Architecture::Attention => "attention",
            Architecture::Convolutional => "cnn",
            Architecture::SqueezeExcitation => "se",
            Architecture::GroupNormTower => "gn",
            Architecture::GemmEpilogue => "gemm",
            Architecture::DepthwiseSeparable => "dws",
            Architecture::LayerNormSeam => "lnseam",
            Architecture::QkRmsNorm => "qk",
            Architecture::ContrastiveHead => "contrastive",
            Architecture::MoeGate => "moe",
            Architecture::AlignedNormGelu => "lngelu",
        }
    }

    /// What this family exists to stress, for the report header.
    pub fn topology(&self) -> &'static str {
        match self {
            Architecture::ResidualStack => "elementwise chains after matmuls",
            Architecture::ElementwiseChain => "pure memory-bound chain, no matmuls",
            Architecture::Attention => "nested matmuls around a reduction",
            Architecture::Convolutional => "layout and spatial fusion",
            Architecture::SqueezeExcitation => "reduce-then-broadcast, no matmul",
            Architecture::GroupNormTower => "two chained reductions per block",
            Architecture::GemmEpilogue => "matmul-dominated, almost no plan space",
            Architecture::DepthwiseSeparable => "two memory-bound conv stages",
            Architecture::LayerNormSeam => "bare norm seams, no matmul anywhere",
            Architecture::QkRmsNorm => "five reduction sites per block, three species",
            Architecture::ContrastiveHead => "matmul-softmax-matmul outside attention",
            Architecture::MoeGate => "gating softmax feeding a fan-out of experts",
            Architecture::AlignedNormGelu => "aligned width, norm then GELU, no residual",
        }
    }
}
