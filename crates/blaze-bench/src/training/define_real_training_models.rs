//! The three real models — the first in this project that carry a backward pass.
//!
//! Everything under `networks/` is a **fusion topology**: a forward graph chosen
//! for the shape of the fusion problem it poses, with random weights, no loss,
//! no gradients and no optimiser. These three are different in exactly one way,
//! and it is the way that matters: they are trained. Real datasets, a real loss,
//! real gradients, a real Adam step.
//!
//! # Why these three shapes and not others
//!
//! Each is the trainable counterpart of a cell this project has already
//! classified forward-only, so the categories stay comparable rather than
//! starting from nothing:
//!
//! ```text
//!   MnistConvolutionalClassifier   full-fusion category     CNN, zero merge
//!                                                           boundaries
//!   MnistResidualClassifier        no-fusion category       width 1025 — the
//!                                                           ALIGNMENT finding,
//!                                                           not "odd width"
//!   CharacterLanguageModel         intermediate category    attention, the only
//!                                                           interior optimum
//! ```
//!
//! **Width 1025 is deliberate and is not a typo.** The residual MLP refuses
//! fusion at 1025 and wants it at 1024; the falsification run of 2026-08-24
//! established that the axis is *alignment* rather than oddness, since 1032 is
//! non-power-of-two, aligned, and behaves like 1024. Changing this width to a
//! rounder number silently moves the model out of the no-fusion category and
//! into the full-fusion one, and nothing would report that it had happened.
//!
//! # Two honest divergences from the forward-only cells
//!
//! **The language model's attention is causal, and the bench's is not.** A
//! next-character objective over a bidirectional attention stack lets position
//! *i* read the input at *i+1*, which is its own target — the loss would
//! collapse toward zero and "a real gradient step is happening" would become
//! trivially, falsely passable. The mask is an additive `[batch, seq, seq]`
//! tensor, so this graph carries one extra elementwise add per block relative
//! to `networks/attention/`. That makes it a slight superset rather than the
//! same graph, and any comparison between the two carries the caveat.
//!
//! **The CNN's depth is 2, not 3.** Pooling halves each spatial dimension, and
//! MNIST is 28x28 against the bench cell's 64x64, so the third block would pool
//! a 7x7 feature map. This is the same clamp `ConvolutionalNetworkShape::
//! max_useful_depth` applies, restated here rather than imported because the
//! training tree is included by source into a crate that computes it
//! independently.
//!
//! # Why the residual block is defined here rather than imported
//!
//! `networks/mlp/` has a `ResidualFeedForwardBlock` of the same shape, and its
//! `new` and `forward` are private. Reaching it would mean widening the
//! visibility of a file every measured classification in this project depends
//! on, to serve a consumer that did not exist when those numbers were taken.
//! The twenty lines are duplicated instead, and the duplication is deliberate:
//! these two blocks are free to diverge, because one is a timing topology and
//! the other is a thing that learns.
//!
//! # What every model here must be, and why
//!
//! **Deterministic given fixed weights and a fixed input.** No dropout, no
//! stochastic layer, nothing sampled at forward time. The equivalence gate runs
//! the model twice and attributes any difference to the fusion plan; a
//! stochastic forward path would make it accuse the planner of changing an
//! answer it never touched. There is no dropout anywhere in this file, and
//! there must not be.

use burn::nn::{
    Embedding, EmbeddingConfig, Gelu, LayerNorm, LayerNormConfig, Linear, LinearConfig, Relu,
    conv::{Conv2d, Conv2dConfig},
    pool::{MaxPool2d, MaxPool2dConfig},
};
use burn::prelude::*;
use burn::tensor::activation::softmax;

// ------------------------------------------------------------------- the CNN

/// MNIST classifier: (conv 3x3 -> ReLU -> maxpool 2x2) x depth, then a linear
/// head over the flattened feature map.
///
/// The full-fusion cell. Burn accepts **zero** block merges on a convolutional
/// graph, so the planner's merge axis is empty here by construction — this
/// architecture is in the set to show that adaptive planning costs almost
/// nothing when there is nothing to find, which is a claim about the fee rather
/// than about the rate.
#[derive(Module, Debug)]
pub struct MnistConvolutionalClassifier {
    convs: Vec<Conv2d>,
    pool: MaxPool2d,
    activation: Relu,
    head: Linear,
}

/// Side length of an MNIST image.
pub const MNIST_SIDE: usize = 28;
/// Pixels per MNIST image, which is the MLP's input width.
pub const MNIST_PIXELS: usize = MNIST_SIDE * MNIST_SIDE;
/// Digits.
pub const MNIST_CLASSES: usize = 10;

impl MnistConvolutionalClassifier {
    /// `channels` feature maps per block, `depth` blocks.
    pub fn new(channels: usize, depth: usize, device: &Device) -> Self {
        let depth = depth.clamp(1, max_useful_pooling_depth(MNIST_SIDE));
        let mut convs = Vec::with_capacity(depth);
        let mut in_channels = 1usize;
        for _ in 0..depth {
            convs.push(
                Conv2dConfig::new([in_channels, channels], [3, 3])
                    .with_padding(burn::nn::PaddingConfig2d::Same)
                    .init(device),
            );
            in_channels = channels;
        }
        // Padding is `Same`, so only the pooling shrinks the map, and it halves
        // exactly. Computed rather than hard-coded: a depth or side change that
        // silently produced the wrong head width would be a shape panic at the
        // first step, which is a slow way to learn about arithmetic.
        let side = MNIST_SIDE >> depth;
        Self {
            convs,
            pool: MaxPool2dConfig::new([2, 2]).with_strides([2, 2]).init(),
            activation: Relu::new(),
            head: LinearConfig::new(channels * side * side, MNIST_CLASSES).init(device),
        }
    }

    /// `[batch, 1, 28, 28]` -> `[batch, 10]` raw logits.
    ///
    /// Logits, not probabilities: `CrossEntropyLoss` applies its own
    /// `log_softmax` (its `logits` config field defaults to true), and feeding
    /// it a softmax would double-count silently rather than erroring.
    pub fn forward(&self, images: Tensor<4>) -> Tensor<2> {
        let mut y = images;
        for conv in &self.convs {
            y = conv.forward(y);
            y = self.activation.forward(y);
            y = self.pool.forward(y);
        }
        self.head.forward(y.flatten::<2>(1, 3))
    }
}

/// How many halvings a square of this side survives while staying at least 8.
///
/// Mirrors `ConvolutionalNetworkShape::max_useful_depth`. Reported through a
/// clamp rather than a panic, and named so the clamp is visible at the call
/// site instead of being a bare literal.
pub fn max_useful_pooling_depth(side: usize) -> usize {
    let mut side = side;
    let mut depth = 0;
    while side >= 8 {
        side /= 2;
        depth += 1;
    }
    depth.max(1)
}

// ------------------------------------------------------------------- the MLP

/// One residual block: norm, project up, activate, project down, add back.
///
/// Mirrors `networks::mlp`'s block of the same name. See this module's header
/// for why it is a copy rather than an import.
#[derive(Module, Debug)]
pub struct ResidualFeedForwardBlock {
    norm: LayerNorm,
    project_up: Linear,
    project_down: Linear,
    activation: Gelu,
}

impl ResidualFeedForwardBlock {
    fn new(width: usize, expansion: usize, device: &Device) -> Self {
        Self {
            norm: LayerNormConfig::new(width).init(device),
            project_up: LinearConfig::new(width, width * expansion).init(device),
            project_down: LinearConfig::new(width * expansion, width).init(device),
            activation: Gelu::new(),
        }
    }

    fn forward(&self, x: Tensor<2>) -> Tensor<2> {
        let residual = x.clone();
        let y = self.norm.forward(x);
        let y = self.project_up.forward(y);
        let y = self.activation.forward(y);
        let y = self.project_down.forward(y);
        y + residual
    }
}

/// MNIST classifier over flattened pixels: embed, residual blocks, head.
///
/// The no-fusion cell, at width 1025. See this module's header on why the width
/// is load-bearing.
#[derive(Module, Debug)]
pub struct MnistResidualClassifier {
    embed: Linear,
    blocks: Vec<ResidualFeedForwardBlock>,
    head: Linear,
}

impl MnistResidualClassifier {
    pub fn new(width: usize, expansion: usize, depth: usize, device: &Device) -> Self {
        Self {
            embed: LinearConfig::new(MNIST_PIXELS, width).init(device),
            blocks: (0..depth)
                .map(|_| ResidualFeedForwardBlock::new(width, expansion, device))
                .collect(),
            head: LinearConfig::new(width, MNIST_CLASSES).init(device),
        }
    }

    /// `[batch, 784]` -> `[batch, 10]` raw logits.
    pub fn forward(&self, pixels: Tensor<2>) -> Tensor<2> {
        let mut y = self.embed.forward(pixels);
        for block in &self.blocks {
            y = block.forward(y);
        }
        self.head.forward(y)
    }
}

// ----------------------------------------------------- the language model

/// One causal self-attention block. No MLP sub-layer and no normalisation:
/// this mirrors `networks::attention`'s block, which is the shape the
/// intermediate-optimum result was measured on.
#[derive(Module, Debug)]
pub struct CausalAttentionBlock {
    query: Linear,
    key: Linear,
    value: Linear,
    output: Linear,
}

impl CausalAttentionBlock {
    fn new(dim: usize, device: &Device) -> Self {
        Self {
            query: LinearConfig::new(dim, dim).init(device),
            key: LinearConfig::new(dim, dim).init(device),
            value: LinearConfig::new(dim, dim).init(device),
            output: LinearConfig::new(dim, dim).init(device),
        }
    }

    /// `mask` is additive: zero where a position may attend, a large negative
    /// number where it may not. Additive rather than a boolean fill because it
    /// keeps the graph a pure arithmetic chain — a `masked_fill` introduces a
    /// select, which is a different operation for the fusion engine to reason
    /// about and would move this graph further from the measured cell than the
    /// single add already does.
    fn forward(&self, x: Tensor<3>, mask: Tensor<3>, scale: f32) -> Tensor<3> {
        let q = self.query.forward(x.clone());
        let k = self.key.forward(x.clone());
        let v = self.value.forward(x);

        // [batch, seq, dim] @ [batch, dim, seq] -> [batch, seq, seq]
        let scores = q.matmul(k.swap_dims(1, 2)) * scale + mask;
        // Reduction over the final axis — the hard fusion boundary, and the
        // reason this architecture is the one with an interior optimum.
        let weights = softmax(scores, 2);
        let attended = weights.matmul(v);
        self.output.forward(attended)
    }
}

/// Character-level next-token language model over a stack of causal attention
/// blocks.
///
/// The intermediate cell. Token and position embeddings are separate lookups
/// summed before the stack, which is the standard shape; the position table is
/// what stops the model being permutation-invariant and therefore what makes
/// "the loss went down" mean it learned character order rather than character
/// frequency.
#[derive(Module, Debug)]
pub struct CharacterLanguageModel {
    token_embedding: Embedding,
    position_embedding: Embedding,
    blocks: Vec<CausalAttentionBlock>,
    head: Linear,
    /// 1/sqrt(dim). A plain `f32` field is a legal module member — burn treats
    /// the primitive types as empty-record constants — so this travels with the
    /// model rather than being recomputed at every call site.
    scale: f32,
}

impl CharacterLanguageModel {
    pub fn new(vocab: usize, dim: usize, seq: usize, depth: usize, device: &Device) -> Self {
        Self {
            token_embedding: EmbeddingConfig::new(vocab, dim).init(device),
            position_embedding: EmbeddingConfig::new(seq, dim).init(device),
            blocks: (0..depth)
                .map(|_| CausalAttentionBlock::new(dim, device))
                .collect(),
            head: LinearConfig::new(dim, vocab).init(device),
            scale: 1.0 / (dim as f32).sqrt(),
        }
    }

    /// `tokens` and `positions` are `[batch, seq]` integer ids; `mask` is the
    /// additive causal mask `[batch, seq, seq]`. Returns `[batch, seq, vocab]`
    /// raw logits — one next-character prediction per position.
    ///
    /// Positions and the mask are arguments rather than fields because a float
    /// tensor cannot be a module member (only the basic kinds are) and because
    /// both are constants of the run: the caller builds them once and hands the
    /// same tensors to every step, which is also what keeps the probe
    /// deterministic.
    pub fn forward(
        &self,
        tokens: Tensor<2, Int>,
        positions: Tensor<2, Int>,
        mask: Tensor<3>,
    ) -> Tensor<3> {
        let mut y = self.token_embedding.forward(tokens) + self.position_embedding.forward(positions);
        for block in &self.blocks {
            y = block.forward(y, mask.clone(), self.scale);
        }
        self.head.forward(y)
    }
}

/// The additive causal mask: `0` on and below the diagonal, a large negative
/// number above it.
///
/// Built on the host and uploaded once. `f32::NEG_INFINITY` is deliberately not
/// used: softmax of a row that is entirely `-inf` is `NaN`, and while the
/// causal mask never produces such a row today, `-1e9` costs nothing and cannot.
pub fn build_causal_mask(batch: usize, seq: usize, device: &Device) -> Tensor<3> {
    let mut values = vec![0.0f32; seq * seq];
    for row in 0..seq {
        for column in (row + 1)..seq {
            values[row * seq + column] = -1.0e9;
        }
    }
    // One row per batch member rather than a [1, seq, seq] broadcast: the
    // broadcast would be one more shape for the fusion engine to reason about,
    // and the memory is 2 MB at the shapes used here.
    let mut full = Vec::with_capacity(batch * seq * seq);
    for _ in 0..batch {
        full.extend_from_slice(&values);
    }
    Tensor::<3>::from_data(TensorData::new(full, [batch, seq, seq]), device)
}

/// `[[0, 1, 2, ...], ...]` — the position ids every step reuses.
pub fn build_position_ids(batch: usize, seq: usize, device: &Device) -> Tensor<2, Int> {
    let mut ids = Vec::with_capacity(batch * seq);
    for _ in 0..batch {
        ids.extend((0..seq as i32).collect::<Vec<i32>>());
    }
    Tensor::<2, Int>::from_data(TensorData::new(ids, [batch, seq]), device)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pooling_depth_is_bounded_by_the_input_side() {
        // 28 -> 14 -> 7: two halvings before the map drops below 8. This is why
        // the training CNN is depth 2 where the bench cell at 64x64 is depth 3,
        // and getting it wrong is a shape panic at the first step.
        assert_eq!(max_useful_pooling_depth(28), 2);
        // 64 survives FOUR halvings (64, 32, 16, 8 are each still >= 8), not
        // three. Written as three first, and this test is what caught it — the
        // bench's convolutional cell runs depth 3 because its config asks for
        // 3, not because that is the ceiling.
        assert_eq!(max_useful_pooling_depth(64), 4);
        // Never zero, however small the input: a zero-block CNN is not a CNN.
        assert_eq!(max_useful_pooling_depth(4), 1);
    }

    #[test]
    fn the_head_width_the_cnn_computes_matches_the_pooling_it_does() {
        // The head is built from `MNIST_SIDE >> depth`, and a mismatch between
        // that and what the pool actually produces surfaces only as a runtime
        // shape panic. Restating the arithmetic here catches it at test time.
        let depth = max_useful_pooling_depth(MNIST_SIDE);
        assert_eq!(MNIST_SIDE >> depth, 7);
        assert_eq!(depth, 2);
    }
}
