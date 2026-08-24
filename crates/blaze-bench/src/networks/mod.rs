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
//! The last four are **built but not classified**: they exist, they run, and
//! no fusion measurement has been taken on any of them. `squeeze_excitation/`
//! and `group_norm/` are candidates for the *intermediate wins* category;
//! `gemm_epilogue/` and `depthwise_separable/` are candidates for *no fusion
//! wins* and *full fusion wins* respectively — added to bring those two rows
//! of the 4/4/4 matrix from one member each to two.
//!
//! These are chosen as **fusion topologies, not as models**. None trains to a
//! useful accuracy and none is tuned; the only properties that matter are the
//! shape of the operation graph the fusion engine sees, and that one definition
//! serves both the timing runs and the numerical check so the two cannot drift
//! apart.
//!
//! Measurement justifies the split. The value of fusion spans three orders of
//! magnitude across these four — refusing to fuse the elementwise chain costs
//! 15×, while insisting on fusing the MLP at width 1025 costs 19% — and each
//! family put its winner in a different place. A single architecture could not
//! have shown that, and a project that tested only one would have drawn a
//! confident wrong conclusion.

pub mod attention;
pub mod convolutional;
pub mod depthwise_separable;
pub mod elementwise;
pub mod gemm_epilogue;
pub mod group_norm;
pub mod mlp;
pub mod squeeze_excitation;

pub use attention::AttentionBlockShape;
pub use convolutional::ConvolutionalNetworkShape;
pub use depthwise_separable::DepthwiseSeparableShape;
pub use elementwise::ElementwiseChainShape;
pub use gemm_epilogue::GemmEpilogueShape;
pub use group_norm::GroupNormTowerShape;
pub use mlp::ResidualStackShape;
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
            _ => None,
        }
    }

    /// Every architecture, for anything that wants to iterate the repertoire.
    ///
    /// Deliberately NOT the set the `selection` branch reproduces — that branch
    /// checks the planner against conclusions v1 measured by hand, and only
    /// four architectures have been measured. An unclassified architecture
    /// appearing there would assert a result nobody has taken.
    pub fn all() -> [Architecture; 8] {
        [
            Architecture::ResidualStack,
            Architecture::ElementwiseChain,
            Architecture::Attention,
            Architecture::Convolutional,
            Architecture::SqueezeExcitation,
            Architecture::GroupNormTower,
            Architecture::GemmEpilogue,
            Architecture::DepthwiseSeparable,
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
        }
    }
}
