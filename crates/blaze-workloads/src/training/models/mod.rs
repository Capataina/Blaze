//! Trainable neural network definitions grouped by architectural family.

pub mod define_branching_models;
pub mod define_sequence_models;
pub mod define_vision_classifiers;

pub use define_branching_models::{
    ExpertBranch, GemmTowerStage, MnistContrastiveClassifier, MnistGemmTowerClassifier,
    MnistMoeClassifier, MoeGateBlock, SimilarityBlock,
};
pub use define_sequence_models::{
    CausalAttentionBlock, CharacterLanguageModel, GptMiniLanguageModel, LlamaDecoderBlock,
    LlamaMiniLanguageModel, LstmCharLanguageModel, TransformerBlock, build_causal_mask,
    build_position_ids,
};
pub use define_vision_classifiers::{
    MNIST_CLASSES, MNIST_PIXELS, MNIST_SIDE, MnistAutoencoder, MnistConvolutionalClassifier,
    MnistResidualClassifier, MnistUnetReconstructor, ResidualFeedForwardBlock, ResidualStage,
    ResnetMiniClassifier, max_useful_pooling_depth,
};
