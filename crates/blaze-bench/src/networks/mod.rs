//! The networks under test.
//!
//! One file per architecture, because each one exists to stress a different
//! *shape of fusion problem* rather than to be an interesting model:
//!
//! ```text
//!   multi_layer_perceptron   elementwise chains after matmuls   BUILT
//!   elementwise_chain        pure memory-bound fusable chain    BUILT
//!   convolutional_network    layout and spatial fusion          not yet
//!   attention_block          nested matmuls around a reduction  not yet
//! ```
//!
//! `elementwise_chain` was added after the MLP returned a flat answer: all 32
//! of its legal partitions landed within 2% of one another. The MLP is
//! matmul-dominated, and matmuls are compute-bound and already autotuned, so
//! the fusion decision was arguing over a small slice of the runtime. The
//! chain removes matmuls entirely, leaving fusion size as the only variable.
//!
//! Nothing here trains to a useful accuracy and nothing here is tuned. The
//! only properties that matter are the shape of the operation graph Burn's
//! fusion engine sees, and that the same definition is reused by both the
//! timing runs and the numerical-equivalence check.

pub mod define_attention_block;
pub mod define_convolutional_network;
pub mod define_elementwise_chain;
pub mod define_multi_layer_perceptron;

pub use define_attention_block::AttentionBlockShape;
pub use define_convolutional_network::ConvolutionalNetworkShape;
pub use define_elementwise_chain::ElementwiseChainShape;
pub use define_multi_layer_perceptron::MultiLayerPerceptronShape;
