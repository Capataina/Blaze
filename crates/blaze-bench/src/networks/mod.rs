//! The architectures under test.
//!
//! One subfolder per architecture family, so the repertoire grows into
//! structure rather than into a flat list. Each family gets its own
//! `CLAUDE.md` describing what shape of fusion problem it exists to pose.
//!
//! ```text
//!   mlp/            elementwise chains after matmuls — the common case
//!   elementwise/    pure memory-bound chain, no matmuls at all
//!   attention/      nested matmuls around a reduction
//!   convolutional/  layout and spatial fusion
//! ```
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
pub mod elementwise;
pub mod mlp;

pub use attention::AttentionBlockShape;
pub use convolutional::ConvolutionalNetworkShape;
pub use elementwise::ElementwiseChainShape;
pub use mlp::ResidualStackShape;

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
}

impl Architecture {
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "mlp" | "residual" => Some(Architecture::ResidualStack),
            "chain" | "elementwise" => Some(Architecture::ElementwiseChain),
            "attention" => Some(Architecture::Attention),
            "cnn" | "convolutional" => Some(Architecture::Convolutional),
            _ => None,
        }
    }

    pub fn all() -> [Architecture; 4] {
        [
            Architecture::ResidualStack,
            Architecture::ElementwiseChain,
            Architecture::Attention,
            Architecture::Convolutional,
        ]
    }

    pub fn name(&self) -> &'static str {
        match self {
            Architecture::ResidualStack => "mlp",
            Architecture::ElementwiseChain => "chain",
            Architecture::Attention => "attention",
            Architecture::Convolutional => "cnn",
        }
    }

    /// What this family exists to stress, for the report header.
    pub fn topology(&self) -> &'static str {
        match self {
            Architecture::ResidualStack => "elementwise chains after matmuls",
            Architecture::ElementwiseChain => "pure memory-bound chain, no matmuls",
            Architecture::Attention => "nested matmuls around a reduction",
            Architecture::Convolutional => "layout and spatial fusion",
        }
    }
}
