//! Convolutional stacks — layout and spatial fusion.
//!
//! The family carrying the one site in Burn's tree that admits to being
//! unscored: `Some(_) => 100, // TODO : proper score calculation` in the NHWC
//! relayout fuser. A relayout is pure data movement, so its fusion cost depends
//! entirely on size and alignment — exactly what a constant score cannot see.
//!
//! Measured: Burn accepts ZERO block merges on this graph, so the merge-level
//! plan space is empty here and any negative result on that axis says nothing.
//! Whether the relayout path executes on Metal at all remains unverified.

pub mod define_convolutional_network;
pub use define_convolutional_network::{ConvolutionalNetwork, ConvolutionalNetworkShape};
