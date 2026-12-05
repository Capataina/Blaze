//! Forward-only fusion topologies shared by `blaze-bench` and `blaze-baseline`.

pub mod build_forward_workloads;
pub mod define_aligned_norm_gelu_stack;
pub mod define_attention_block;
pub mod define_contrastive_similarity_head;
pub mod define_convolutional_network;
pub mod define_depthwise_separable_stack;
pub mod define_elementwise_chain;
pub mod define_gemm_epilogue_stack;
pub mod define_group_norm_tower;
pub mod define_layernorm_seam_stack;
pub mod define_llama_decoder_block;
pub mod define_moe_gate_block;
pub mod define_qk_rmsnorm_block;
pub mod define_residual_mlp_stack;
pub mod define_shared_trunk_block;
pub mod define_squeeze_excitation_block;
pub mod define_unet_skip_block;

pub use build_forward_workloads::{
    ForwardWorkload, WorkloadConfig, build as build_forward_workload,
};
pub use define_aligned_norm_gelu_stack::AlignedNormGeluShape;
pub use define_attention_block::AttentionBlockShape;
pub use define_contrastive_similarity_head::ContrastiveHeadShape;
pub use define_convolutional_network::ConvolutionalNetworkShape;
pub use define_depthwise_separable_stack::DepthwiseSeparableShape;
pub use define_elementwise_chain::ElementwiseChainShape;
pub use define_gemm_epilogue_stack::GemmEpilogueShape;
pub use define_group_norm_tower::GroupNormTowerShape;
pub use define_layernorm_seam_stack::LayerNormSeamShape;
pub use define_llama_decoder_block::LlamaDecoderShape;
pub use define_moe_gate_block::MoeGateShape;
pub use define_qk_rmsnorm_block::QkRmsNormBlockShape;
pub use define_residual_mlp_stack::ResidualStackShape;
pub use define_shared_trunk_block::SharedTrunkShape;
pub use define_squeeze_excitation_block::SqueezeExcitationShape;
pub use define_unet_skip_block::UnetSkipShape;

/// Closed registry of forward-only fusion topologies.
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
    LayerNormSeam,
    QkRmsNorm,
    ContrastiveHead,
    MoeGate,
    AlignedNormGelu,
    SharedTrunk,
    LlamaMini,
    UnetTiny,
}

impl Architecture {
    pub fn parse(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "mlp" | "residual" => Some(Self::ResidualStack),
            "chain" | "elementwise" => Some(Self::ElementwiseChain),
            "attention" => Some(Self::Attention),
            "cnn" | "convolutional" => Some(Self::Convolutional),
            "se" | "se_block" | "squeeze_excitation" => Some(Self::SqueezeExcitation),
            "gn" | "groupnorm" | "group_norm" => Some(Self::GroupNormTower),
            "gemm" | "gemm_epilogue" => Some(Self::GemmEpilogue),
            "dws" | "depthwise" | "depthwise_separable" => Some(Self::DepthwiseSeparable),
            "lnseam" | "layernorm_seam" => Some(Self::LayerNormSeam),
            "qk" | "qk_rmsnorm" => Some(Self::QkRmsNorm),
            "contrastive" | "contrastive_head" => Some(Self::ContrastiveHead),
            "moe" | "moe_gate" => Some(Self::MoeGate),
            "lngelu" | "aligned_norm_gelu" => Some(Self::AlignedNormGelu),
            "trunk" | "shared_trunk" => Some(Self::SharedTrunk),
            "llama" | "llama_mini" | "llama-mini" => Some(Self::LlamaMini),
            "unet" | "unet_tiny" | "unet-tiny" => Some(Self::UnetTiny),
            _ => None,
        }
    }

    pub fn all() -> [Self; 16] {
        [
            Self::ResidualStack,
            Self::ElementwiseChain,
            Self::Attention,
            Self::Convolutional,
            Self::SqueezeExcitation,
            Self::GroupNormTower,
            Self::GemmEpilogue,
            Self::DepthwiseSeparable,
            Self::LayerNormSeam,
            Self::QkRmsNorm,
            Self::ContrastiveHead,
            Self::MoeGate,
            Self::AlignedNormGelu,
            Self::SharedTrunk,
            Self::LlamaMini,
            Self::UnetTiny,
        ]
    }

    pub fn name(&self) -> &'static str {
        match self {
            Self::ResidualStack => "mlp",
            Self::ElementwiseChain => "chain",
            Self::Attention => "attention",
            Self::Convolutional => "cnn",
            Self::SqueezeExcitation => "se",
            Self::GroupNormTower => "gn",
            Self::GemmEpilogue => "gemm",
            Self::DepthwiseSeparable => "dws",
            Self::LayerNormSeam => "lnseam",
            Self::QkRmsNorm => "qk",
            Self::ContrastiveHead => "contrastive",
            Self::MoeGate => "moe",
            Self::AlignedNormGelu => "lngelu",
            Self::SharedTrunk => "trunk",
            Self::LlamaMini => "llama_mini",
            Self::UnetTiny => "unet_tiny",
        }
    }

    pub fn topology(&self) -> &'static str {
        match self {
            Self::ResidualStack => "elementwise chains after matmuls",
            Self::ElementwiseChain => "pure memory-bound chain, no matmuls",
            Self::Attention => "nested matmuls around a reduction",
            Self::Convolutional => "layout and spatial fusion",
            Self::SqueezeExcitation => "reduce-then-broadcast, no matmul",
            Self::GroupNormTower => "two chained reductions per block",
            Self::GemmEpilogue => "matmul-dominated, almost no plan space",
            Self::DepthwiseSeparable => "two memory-bound conv stages",
            Self::LayerNormSeam => "bare norm seams, no matmul anywhere",
            Self::QkRmsNorm => "five reduction sites per block, three species",
            Self::ContrastiveHead => "matmul-softmax-matmul outside attention",
            Self::MoeGate => "gating softmax feeding a fan-out of experts",
            Self::AlignedNormGelu => "aligned width, norm then GELU, no residual",
            Self::SharedTrunk => "one reduction fanning out to UNGATED sibling heads",
            Self::LlamaMini => "RMSNorm + RoPE + GQA + SwiGLU modern LLM decoder",
            Self::UnetTiny => "encoder-decoder with long-range skip concatenations",
        }
    }
}
