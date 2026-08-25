//! The real models — the only graphs in this project that carry a backward pass.
//!
//! Ten of them as of 2026-08-25: three founding workloads, one per forward-only
//! fusion class; three built for the no-fusion hunt after all three of the first
//! set kept Burn's own plan under training; and four for the production round,
//! which are real architectures with real trainer features rather than fusion
//! topologies wearing a loss.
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
//! # What every model here must be, and why the rule changed
//!
//! **Deterministic under the probe, given fixed weights and a fixed input.**
//! The equivalence gate runs the model twice and attributes any difference to
//! the fusion plan; a stochastic forward path would make it accuse the planner
//! of changing an answer it never touched.
//!
//! This file used to say "no dropout, no stochastic layer, nothing sampled at
//! forward time… there is no dropout anywhere in this file, and there must not
//! be." **That was true until the production round and is now false** — three of
//! the four models added on 2026-08-25 carry dropout, and one carries batch
//! normalisation, which is stateful rather than stochastic and breaks
//! determinism a different way. Leaving the old sentence standing would have
//! taught the next author that this file's invariants do not bind.
//!
//! The rule that replaces it is narrower and is a fact about the framework
//! rather than about our discipline: **stochastic and stateful layers in this
//! Burn revision branch on `input.device().is_autodiff()`,** and the probe runs
//! `model.valid()` against inputs built on the plain device, so every one of
//! them takes its inference branch. A sweep of `burn-nn` for `is_autodiff`
//! returns exactly four sites and there is no fifth:
//!
//! ```text
//!   Dropout        returns its input unchanged on a non-autodiff device
//!   RRelu          fixed midpoint slope, identical to LeakyReLU
//!   GaussianNoise  returns its input unchanged
//!   BatchNorm      NOT stochastic, but STATEFUL — on an autodiff device it
//!                  updates its running buffers, so two consecutive calls on
//!                  one differ
//! ```
//!
//! So what a model here must not do is introduce randomness or state that is
//! **not** device-gated — a hand-rolled sampling step, an explicit RNG, a
//! counter mutated in `forward`. Adding a stock `burn-nn` layer is safe;
//! inventing one is not, and it is the sort of thing that fails as a false
//! accusation against the planner rather than as an error.
//!
//! The cost is that the probe verifies the **inference** graph rather than the
//! training graph on any model carrying one of those four. That is stated in
//! `CLAUDE.md` and is a real narrowing of the equivalence claim.

use burn::nn::{
    BatchNorm, BatchNormConfig, Dropout, DropoutConfig, Embedding, EmbeddingConfig, Gelu, LayerNorm,
    LayerNormConfig, Linear, LinearConfig, Lstm, LstmConfig, Relu,
    attention::{MhaInput, MultiHeadAttention, MultiHeadAttentionConfig},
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

// ==================================================================
// The no-fusion hunt — three more architectures, added 2026-08-25
// ==================================================================
//
// The owner's contingency rule: when a workload lands outside its predicted
// class under training, it is replaced and the hunt continues until one-per-
// class holds IN THE TRAINING REGIME. All three original workloads kept Burn's
// plan, so the no-fusion row needs candidates that are genuinely different
// architectures rather than further MLP or attention shape variants.
//
// Each of these three reproduces a graph `blaze-bench` has already measured
// forward-only, **at the shape it was measured at**, because comparability with
// the forward-only classification is the entire point. The bodies below are
// transcribed from `networks/`, not reinvented:
//
// ```text
//   contrastive  b1024 w1024 emb768 d6   forward NONE, -3.14% at 1.9x
//                                        the one no-fusion CLASSIFICATION row
//                                        never tested under training
//   gemm         b1024 w512 d2           forward UNCLASSIFIABLE — its fusion
//                                        envelope (+9.62%) sits inside its own
//                                        +-10.25% band. A pure matmul chain
//                                        gives the elementwise fusers the least
//                                        to weld, so it is a serious no-fusion
//                                        candidate under training
//   moe          b256 w1024 E4 e4 d4     forward INTERMEDIATE, -11.35% at 4.8x
//                                        — the largest interior margin held,
//                                        and a third witness if it repeats
// ```
//
// # All three are MNIST classifiers, and that is a fidelity decision
//
// Every one of these bodies is `[batch, width] -> [batch, width]`. Wrapping it
// as an MNIST classifier costs exactly two matmuls — an input embedding and a
// linear head — around a body of tens of GFLOPs, which is the same wrapper the
// residual MLP already carries and is structurally negligible against what it
// surrounds.
//
// The mixture-of-experts was offered a character language model as an
// alternative and does not take it: its body is two-dimensional, so a
// sequence model would have to fold `[batch, seq, width]` down to
// `[batch * seq, width]`, and the folded batch is what the measured cell fixes
// at 256. A char-LM at seq 256 would run the body at batch 2048 and stop being
// the cell that was measured. MNIST keeps the batch dimension the bench set.

// ---------------------------------------------- contrastive similarity head

/// One similarity block: project down, self-similarity, softmax over the batch
/// axis, mix, project back, residual.
///
/// Transcribed from `networks/contrastive_head/`. The reduction is over **dim
/// 1 of a square `[batch, batch]` matrix**, which is the batch dimension — every
/// sample's weights are a distribution over the whole batch rather than over a
/// sequence axis. That is the property the family exists to pose and the reason
/// `batch` is the only quadratic term in the shape.
#[derive(Module, Debug)]
pub struct SimilarityBlock {
    project: Linear,
    restore: Linear,
}

impl SimilarityBlock {
    fn new(width: usize, embed: usize, device: &Device) -> Self {
        Self {
            project: LinearConfig::new(width, embed).init(device),
            restore: LinearConfig::new(embed, width).init(device),
        }
    }

    fn forward(&self, x: Tensor<2>, scale: f32) -> Tensor<2> {
        let residual = x.clone();
        let projected = self.project.forward(x);

        // [batch, embed] @ [embed, batch] -> [batch, batch]. Scaled before the
        // exponential, not after, so the logits do not grow with `embed`.
        let scores = projected.clone().matmul(projected.clone().swap_dims(0, 1)) * scale;
        let weights = softmax(scores, 1);
        let mixed = weights.matmul(projected);

        self.restore.forward(mixed) + residual
    }
}

/// MNIST classifier whose body is the measured contrastive similarity stack.
///
/// The trunk is one layer on purpose, transcribed as such: widening it would
/// make the workload measure an encoder's fusion behaviour rather than the
/// matmul-softmax-matmul sandwich's.
#[derive(Module, Debug)]
pub struct MnistContrastiveClassifier {
    embed: Linear,
    trunk: Linear,
    activation: Gelu,
    blocks: Vec<SimilarityBlock>,
    head: Linear,
    scale: f32,
}

impl MnistContrastiveClassifier {
    pub fn new(width: usize, embed_dim: usize, depth: usize, device: &Device) -> Self {
        Self {
            embed: LinearConfig::new(MNIST_PIXELS, width).init(device),
            trunk: LinearConfig::new(width, width).init(device),
            activation: Gelu::new(),
            blocks: (0..depth)
                .map(|_| SimilarityBlock::new(width, embed_dim, device))
                .collect(),
            head: LinearConfig::new(width, MNIST_CLASSES).init(device),
            // Attention's 1/sqrt(dim) applied to the similarity's own inner
            // dimension, exactly as the bench graph designs it.
            scale: 1.0 / (embed_dim as f32).sqrt(),
        }
    }

    /// `[batch, 784]` -> `[batch, 10]` raw logits.
    pub fn forward(&self, pixels: Tensor<2>) -> Tensor<2> {
        let mut y = self
            .activation
            .forward(self.trunk.forward(self.embed.forward(pixels)));
        for block in &self.blocks {
            y = block.forward(y, self.scale);
        }
        self.head.forward(y)
    }
}

// ------------------------------------------------------------- gemm tower

/// One tower stage: a square matmul and its elementwise epilogue.
#[derive(Module, Debug)]
pub struct GemmTowerStage {
    linear: Linear,
    activation: Relu,
}

/// MNIST classifier through the measured matmul chain.
///
/// The point of this graph is that it is matmul-dominated: every stage is
/// `width x width` with a single ReLU between, so the elementwise fusers have
/// almost nothing to weld. `depth = 2` is the shape that produced this
/// project's reproduced 21.5% unfused win on the original five-operation chain.
#[derive(Module, Debug)]
pub struct MnistGemmTowerClassifier {
    embed: Linear,
    stages: Vec<GemmTowerStage>,
    final_layer: Linear,
    head: Linear,
}

impl MnistGemmTowerClassifier {
    pub fn new(width: usize, depth: usize, device: &Device) -> Self {
        Self {
            embed: LinearConfig::new(MNIST_PIXELS, width).init(device),
            stages: (0..depth)
                .map(|_| GemmTowerStage {
                    linear: LinearConfig::new(width, width).init(device),
                    activation: Relu::new(),
                })
                .collect(),
            final_layer: LinearConfig::new(width, width).init(device),
            head: LinearConfig::new(width, MNIST_CLASSES).init(device),
        }
    }

    /// `[batch, 784]` -> `[batch, 10]` raw logits.
    pub fn forward(&self, pixels: Tensor<2>) -> Tensor<2> {
        let mut y = self.embed.forward(pixels);
        for stage in &self.stages {
            y = stage.activation.forward(stage.linear.forward(y));
        }
        self.head.forward(self.final_layer.forward(y))
    }
}

// ------------------------------------------------------ mixture of experts

/// One expert body: project up, activate, project down.
///
/// Structurally identical to the residual stack's feed-forward body, and that
/// is deliberate in the bench graph — it keeps the difference between this
/// family and the MLP down to the gate and the fan-out rather than to the
/// expert internals.
#[derive(Module, Debug)]
pub struct ExpertBranch {
    project_up: Linear,
    project_down: Linear,
}

/// One block: a gating softmax, a dense fan-out into expert branches, a
/// weighted join, and a residual.
#[derive(Module, Debug)]
pub struct MoeGateBlock {
    gate: Linear,
    experts: Vec<ExpertBranch>,
}

/// MNIST classifier through the measured mixture-of-experts stack.
///
/// The forward-only cell is the largest interior margin this project holds,
/// −11.35% at 4.8× signal-to-noise, with a winning cut set invariant across
/// expert counts. If the planner finds an intermediate here under training it
/// is a third witness for the interior-optimum claim.
#[derive(Module, Debug)]
pub struct MnistMoeClassifier {
    embed: Linear,
    blocks: Vec<MoeGateBlock>,
    activation: Gelu,
    head: Linear,
}

impl MnistMoeClassifier {
    pub fn new(
        width: usize,
        experts: usize,
        expansion: usize,
        depth: usize,
        device: &Device,
    ) -> Self {
        Self {
            embed: LinearConfig::new(MNIST_PIXELS, width).init(device),
            blocks: (0..depth)
                .map(|_| MoeGateBlock {
                    gate: LinearConfig::new(width, experts).init(device),
                    experts: (0..experts)
                        .map(|_| ExpertBranch {
                            project_up: LinearConfig::new(width, width * expansion).init(device),
                            project_down: LinearConfig::new(width * expansion, width).init(device),
                        })
                        .collect(),
                })
                .collect(),
            activation: Gelu::new(),
            head: LinearConfig::new(width, MNIST_CLASSES).init(device),
        }
    }

    /// `[batch, 784]` -> `[batch, 10]` raw logits.
    pub fn forward(&self, pixels: Tensor<2>) -> Tensor<2> {
        let mut y = self.embed.forward(pixels);
        for block in &self.blocks {
            let residual = y.clone();

            // The gate: a matmul down to one score per expert, then a
            // reduction across the expert axis. That boundary is what the
            // family poses — a matmul feeds it, and a weighted sum of matmul
            // outputs consumes it.
            let gate = softmax(block.gate.forward(y.clone()), 1);
            let [batch, _] = gate.dims();

            // FAN-OUT. Every expert consumes the same `y`, so these chains are
            // siblings sharing one producer — the topology this family exists
            // to pose. The mixture is DENSE: every expert sees every sample, so
            // cost scales linearly with the expert count.
            let mut mixed: Option<Tensor<2>> = None;
            for (index, expert) in block.experts.iter().enumerate() {
                let hidden = expert.project_up.forward(y.clone());
                let hidden = self.activation.forward(hidden);
                let output = expert.project_down.forward(hidden);

                // `slice` preserves rank, so this is already `[batch, 1]` and
                // no reshape follows. Not a shortcut: a rank-preserving reshape
                // would still be a node the fusion engine has to decide about,
                // and adding one that does nothing would pollute the very thing
                // being measured.
                let weight = gate.clone().slice([0..batch, index..index + 1]);

                // JOIN. Accumulating rather than collecting-then-summing keeps
                // the graph a left-leaning chain of adds, which is the shape a
                // real mixture emits. The running sum is seeded with the first
                // weighted output rather than with a zeros tensor, so there are
                // `experts - 1` adds and not `experts`.
                let weighted = output * weight;
                mixed = Some(match mixed {
                    Some(running) => running + weighted,
                    None => weighted,
                });
            }

            y = mixed.expect("every block has at least one expert") + residual;
        }
        self.head.forward(y)
    }
}

// ==================================================================
// The production round — real architectures, real trainer features
// ==================================================================
//
// The owner's direction, 2026-08-25: the architectures so far are not how real
// networks are trained. Everything above is a fusion topology wearing a loss —
// a body lifted from `networks/` with an embedding and a head bolted on, a
// constant learning rate, no regularisation and no schedule.
//
// These four are real architectures with real trainer features, kept
// deliberately light: MNIST and tiny-Shakespeare scale, per-run minutes.
//
// ```text
//   gpt_mini      transformer char-LM   dropout, label smoothing, AdamW +
//                                       weight decay, cosine LR with warmup
//   resnet_mini   residual CNN          batch norm, skips, label smoothing,
//                                       step-decay LR
//   lstm_char     recurrent char-LM     the genuinely different EXECUTION
//                                       shape: a sequential recurrence
//   autoencoder   dense autoencoder     a different LOSS and gradient
//                                       structure — MSE, no softmax anywhere
// ```
//
// # Determinism, which these four make harder and the device settles
//
// The verification probe must be a deterministic function of fixed state, and
// three of these four introduce something that is not. The mechanism that saves
// it is the same one in every case, and it was read out of the vendored source
// rather than assumed: **stochastic and stateful layers in this Burn revision
// branch on `input.device().is_autodiff()`.**
//
// ```text
//   Dropout        returns its input unchanged on a non-autodiff device
//   RRelu          fixed midpoint slope, identical to LeakyReLU
//   GaussianNoise  returns its input unchanged
//   BatchNorm      NOT stochastic, but stateful — on an autodiff device it
//                  computes batch statistics and UPDATES its running buffers,
//                  so two consecutive calls give two different answers
// ```
//
// The probe runs `model.valid()` against inputs built on the **plain** device,
// so all four take their inference branch and the probe is deterministic for
// free. That is why dropout is left at a real 0.1 here rather than zeroed:
// zeroing it would remove a trainer feature this round exists to exercise, and
// it buys nothing the device gating does not already give.
//
// **The cost is a limitation of the gate, and it is stated rather than hidden.**
// On a non-autodiff device these layers take a *different code path*, so the
// probe verifies the inference graph rather than the training graph. The
// equivalence claim on `gpt_mini` and `resnet_mini` is therefore narrower than
// on the earlier workloads: it says the chosen plan computes the framework's
// answers *on the inference graph*. Nothing here verifies the training graph's
// arithmetic, and no probe built on `valid()` can.

// ------------------------------------------------------------------ gpt_mini

/// One full pre-norm transformer block: `LN -> MHA -> residual -> LN -> MLP ->
/// residual`.
///
/// This is the shape the round is about. `networks/attention/` is a bare
/// `QK^T -> softmax -> @V -> proj` core with no normalisation, no MLP sub-layer
/// and no dropout; a real block wraps that core in four more things, and
/// whether the core's fusion behaviour survives the wrapping is the question.
///
/// # Comparability, stated exactly
///
/// This is a **superset** of the measured attention cell, not the same graph.
/// At `dim 256, seq 256, batch 8, 4 blocks` the core matches the v1 gate shape,
/// and the block adds two LayerNorms, a 4x MLP, a causal mask fill and dropout
/// nodes per block. Read a result here as being about a transformer block whose
/// core is the measured cell — never as a re-measurement of that cell.
/// # Burn ships a `TransformerEncoder`, and it was declined
///
/// `TransformerEncoderConfig::new(d_model, d_ff, n_heads, n_layers)` carries
/// `norm_first`, defaults its feed-forward activation to GELU, and takes the
/// same `mask_attn` — so with `norm_first = true` it is the same shape as the
/// block below, and using it would have been less code.
///
/// It was declined because this is a **fusion** study. The graph the engine
/// sees is the measured object, so it has to be one this file states rather
/// than one a framework module composes: the placement of dropout, whether the
/// residual takes the normalised or un-normalised input, and how many nodes sit
/// between the softmax and the projection are all things a measurement here
/// depends on and a library is free to change under a version bump.
///
/// Revival condition: if this project ever wants a result about *Burn's own*
/// transformer rather than about a transformer, the encoder is the right thing
/// to measure and this block is the wrong one.
#[derive(Module, Debug)]
pub struct TransformerBlock {
    norm_attention: LayerNorm,
    attention: MultiHeadAttention,
    norm_feedforward: LayerNorm,
    feedforward_in: Linear,
    feedforward_out: Linear,
    activation: Gelu,
    dropout: Dropout,
}

impl TransformerBlock {
    fn new(dim: usize, heads: usize, expansion: usize, dropout: f64, device: &Device) -> Self {
        Self {
            norm_attention: LayerNormConfig::new(dim).init(device),
            // Dropout is left ON at the configured probability. Burn applies it
            // to the RAW SCORES, before masking and before the softmax, which
            // is an unusual placement — it puts an elementwise multiply
            // immediately upstream of the reduction that this whole project's
            // intermediate results hinge on. Worth knowing when reading a plan.
            attention: MultiHeadAttentionConfig::new(dim, heads)
                .with_dropout(dropout)
                .init(device),
            norm_feedforward: LayerNormConfig::new(dim).init(device),
            feedforward_in: LinearConfig::new(dim, dim * expansion).init(device),
            feedforward_out: LinearConfig::new(dim * expansion, dim).init(device),
            activation: Gelu::new(),
            dropout: DropoutConfig::new(dropout).init(),
        }
    }

    /// `[batch, seq, dim]` -> `[batch, seq, dim]`.
    fn forward(&self, x: Tensor<3>, causal: Tensor<3, Bool>) -> Tensor<3> {
        // Pre-norm, which is what every modern transformer uses: it is what
        // makes a deep stack trainable without a warmup long enough to hide the
        // instability. The residual is added to the UN-normalised input.
        let normed = self.norm_attention.forward(x.clone());
        let attended = self
            .attention
            .forward(MhaInput::self_attn(normed).mask_attn(causal))
            .context;
        let x = x + self.dropout.forward(attended);

        let normed = self.norm_feedforward.forward(x.clone());
        let hidden = self.activation.forward(self.feedforward_in.forward(normed));
        let projected = self.feedforward_out.forward(hidden);
        x + self.dropout.forward(projected)
    }
}

/// A real transformer character language model.
#[derive(Module, Debug)]
pub struct GptMiniLanguageModel {
    token_embedding: Embedding,
    position_embedding: Embedding,
    embedding_dropout: Dropout,
    blocks: Vec<TransformerBlock>,
    norm_final: LayerNorm,
    head: Linear,
}

impl GptMiniLanguageModel {
    pub fn new(
        vocab: usize,
        dim: usize,
        seq: usize,
        depth: usize,
        heads: usize,
        expansion: usize,
        dropout: f64,
        device: &Device,
    ) -> Self {
        Self {
            token_embedding: EmbeddingConfig::new(vocab, dim).init(device),
            position_embedding: EmbeddingConfig::new(seq, dim).init(device),
            embedding_dropout: DropoutConfig::new(dropout).init(),
            blocks: (0..depth)
                .map(|_| TransformerBlock::new(dim, heads, expansion, dropout, device))
                .collect(),
            // The final norm before the head, which every GPT-style model
            // carries and which is easy to leave out — without it the head
            // reads an un-normalised residual stream whose scale grows with
            // depth.
            norm_final: LayerNormConfig::new(dim).init(device),
            head: LinearConfig::new(dim, vocab).init(device),
        }
    }

    /// `[batch, seq]` token ids -> `[batch, seq, vocab]` raw logits.
    ///
    /// `causal` comes from Burn's `generate_autoregressive_mask`, where **true
    /// means masked out**. It is built once by the caller rather than per
    /// forward: it is a constant of the run, and rebuilding it each step would
    /// add an allocation and a graph node per step for no reason.
    pub fn forward(
        &self,
        tokens: Tensor<2, Int>,
        positions: Tensor<2, Int>,
        causal: Tensor<3, Bool>,
    ) -> Tensor<3> {
        let mut y = self.embedding_dropout.forward(
            self.token_embedding.forward(tokens) + self.position_embedding.forward(positions),
        );
        for block in &self.blocks {
            y = block.forward(y, causal.clone());
        }
        self.head.forward(self.norm_final.forward(y))
    }
}

// --------------------------------------------------------------- resnet_mini

/// One residual stage: `conv-bn-relu -> conv-bn -> (+ skip) -> relu`.
///
/// The skip carries a 1x1 projection **only when the shape changes**, which is
/// how a real ResNet does it: an identity skip is free, and inserting a 1x1
/// convolution where the shapes already match would add a matmul per block for
/// nothing. The `Option` is therefore load-bearing rather than defensive.
#[derive(Module, Debug)]
pub struct ResidualStage {
    conv_a: Conv2d,
    norm_a: BatchNorm,
    conv_b: Conv2d,
    norm_b: BatchNorm,
    projection: Option<Conv2d>,
    projection_norm: Option<BatchNorm>,
    activation: Relu,
}

impl ResidualStage {
    fn new(in_channels: usize, out_channels: usize, stride: usize, device: &Device) -> Self {
        let changes_shape = in_channels != out_channels || stride != 1;
        Self {
            conv_a: Conv2dConfig::new([in_channels, out_channels], [3, 3])
                .with_padding(burn::nn::PaddingConfig2d::Same)
                .with_stride([stride, stride])
                .init(device),
            norm_a: BatchNormConfig::new(out_channels).init(device),
            conv_b: Conv2dConfig::new([out_channels, out_channels], [3, 3])
                .with_padding(burn::nn::PaddingConfig2d::Same)
                .init(device),
            norm_b: BatchNormConfig::new(out_channels).init(device),
            projection: changes_shape.then(|| {
                Conv2dConfig::new([in_channels, out_channels], [1, 1])
                    .with_stride([stride, stride])
                    .init(device)
            }),
            projection_norm: changes_shape.then(|| BatchNormConfig::new(out_channels).init(device)),
            activation: Relu::new(),
        }
    }

    fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        // The skip is taken from the INPUT, before either convolution — that
        // is what makes it a residual connection rather than a second path
        // through the same computation.
        let skip = match (&self.projection, &self.projection_norm) {
            (Some(conv), Some(norm)) => norm.forward(conv.forward(x.clone())),
            _ => x.clone(),
        };

        let y = self.activation.forward(self.norm_a.forward(self.conv_a.forward(x)));
        // No activation before the add: the second normalisation feeds the
        // residual directly and the ReLU comes after the join. Putting it
        // before would stop the skip carrying negative values, which is most of
        // what it is for.
        let y = self.norm_b.forward(self.conv_b.forward(y));
        self.activation.forward(y + skip)
    }
}

/// A small residual convolutional network for MNIST — nine convolutions.
///
/// Real vision training in miniature: batch normalisation, skip connections,
/// a downsampling stride between stages, and global average pooling instead of
/// a flatten, which is what every ResNet since the original has used.
///
/// # Hypothesis, recorded before measuring
///
/// Full-fusion class, with Blaze tying at a small fee. The bench's plain CNN
/// discovers **zero** merge boundaries forward-only, so the convolutional
/// family has never offered the merge axis anything; batch norm and the skip
/// joins add elementwise work between the convolutions, so the interesting
/// number here is the training-graph boundary count rather than a comparison
/// against a forward-only verdict that does not exist.
#[derive(Module, Debug)]
pub struct ResnetMiniClassifier {
    stem: Conv2d,
    stem_norm: BatchNorm,
    activation: Relu,
    stages: Vec<ResidualStage>,
    head: Linear,
}

impl ResnetMiniClassifier {
    /// `widths` gives the channel count per stage; the first stage keeps the
    /// stem's spatial size and each later stage halves it with a stride-2
    /// convolution.
    pub fn new(stem_channels: usize, widths: &[usize], device: &Device) -> Self {
        let mut stages = Vec::with_capacity(widths.len() * 1);
        let mut channels = stem_channels;
        for (index, width) in widths.iter().enumerate() {
            let stride = if index == 0 { 1 } else { 2 };
            stages.push(ResidualStage::new(channels, *width, stride, device));
            channels = *width;
        }
        Self {
            stem: Conv2dConfig::new([1, stem_channels], [3, 3])
                .with_padding(burn::nn::PaddingConfig2d::Same)
                .init(device),
            stem_norm: BatchNormConfig::new(stem_channels).init(device),
            activation: Relu::new(),
            stages,
            head: LinearConfig::new(channels, MNIST_CLASSES).init(device),
        }
    }

    /// `[batch, 1, 28, 28]` -> `[batch, 10]` raw logits.
    pub fn forward(&self, images: Tensor<4>) -> Tensor<2> {
        let mut y = self
            .activation
            .forward(self.stem_norm.forward(self.stem.forward(images)));
        for stage in &self.stages {
            y = stage.forward(y);
        }
        // Global average pooling over the spatial axes, done with `mean_dim`
        // rather than an adaptive pool module so the graph is an explicit pair
        // of reductions. Each `mean_dim` keeps its axis at size 1, so the two
        // calls leave `[batch, channels, 1, 1]` and the flatten is exact.
        let pooled = y.mean_dim(3).mean_dim(2);
        self.head.forward(pooled.flatten::<2>(1, 3))
    }
}

// ----------------------------------------------------------------- lstm_char

/// A recurrent character language model — the genuinely different execution
/// shape in this repertoire.
///
/// # Hypothesis, recorded before measuring
///
/// **The strongest remaining structural hope for a no-fusion winner.** Every
/// other workload here is a wide feed-forward graph whose operations are
/// available to the fuser all at once. A recurrence is the opposite: the
/// timestep loop is a long dependency chain of small kernels, each waiting on
/// the last, so there is little parallel surface to weld and a fuser that
/// bundles aggressively may simply be lengthening the critical path.
///
/// Burn's `Lstm` is `batch_first` by default and returns **all** timesteps
/// alongside the final state, which is what a language model needs — one
/// prediction per position rather than one per sequence.
#[derive(Module, Debug)]
pub struct LstmCharLanguageModel {
    embedding: Embedding,
    layers: Vec<Lstm>,
    dropout: Dropout,
    head: Linear,
}

impl LstmCharLanguageModel {
    pub fn new(
        vocab: usize,
        embed: usize,
        hidden: usize,
        layers: usize,
        dropout: f64,
        device: &Device,
    ) -> Self {
        let mut stack = Vec::with_capacity(layers);
        let mut input_width = embed;
        for _ in 0..layers {
            // `new(d_input, d_hidden, bias)` — all three positional.
            stack.push(LstmConfig::new(input_width, hidden, true).init(device));
            input_width = hidden;
        }
        Self {
            embedding: EmbeddingConfig::new(vocab, embed).init(device),
            layers: stack,
            dropout: DropoutConfig::new(dropout).init(),
            head: LinearConfig::new(hidden, vocab).init(device),
        }
    }

    /// `[batch, seq]` token ids -> `[batch, seq, vocab]` raw logits.
    ///
    /// No positional embedding, deliberately: a recurrence carries order in its
    /// state, which is the whole reason it is a different execution shape.
    pub fn forward(&self, tokens: Tensor<2, Int>) -> Tensor<3> {
        let mut y = self.embedding.forward(tokens);
        for layer in &self.layers {
            // `None` starts from a zero state each batch. Carrying state across
            // batches would be truncated backpropagation through time, which is
            // a different training regime and would make each step depend on
            // the one before — so a step would stop being independent and the
            // arms could not be compared step for step.
            let (output, _final_state) = layer.forward(y, None);
            y = self.dropout.forward(output);
        }
        self.head.forward(y)
    }
}

// --------------------------------------------------------------- autoencoder

/// A dense MNIST autoencoder — a different loss and gradient structure.
///
/// # Hypothesis, recorded before measuring
///
/// Genuinely open. Every graph this project has measured ends in a softmax
/// cross-entropy, so the backward graph has had one shape throughout. This one
/// has **no classifier head and no softmax anywhere**: its target is its input,
/// its loss is a mean squared error, and the gradient that enters the network
/// is a plain elementwise difference rather than a softmax Jacobian. What that
/// does to the fusion decisions on the backward pass is not something any
/// existing result predicts.
#[derive(Module, Debug)]
pub struct MnistAutoencoder {
    encoder: Vec<Linear>,
    decoder: Vec<Linear>,
    activation: Gelu,
}

impl MnistAutoencoder {
    /// `widths` is the encoder's descent, ending at the bottleneck; the decoder
    /// mirrors it back up to the pixel count.
    pub fn new(widths: &[usize], device: &Device) -> Self {
        let mut encoder = Vec::new();
        let mut width = MNIST_PIXELS;
        for target in widths {
            encoder.push(LinearConfig::new(width, *target).init(device));
            width = *target;
        }
        let mut decoder = Vec::new();
        for target in widths.iter().rev().skip(1) {
            decoder.push(LinearConfig::new(width, *target).init(device));
            width = *target;
        }
        decoder.push(LinearConfig::new(width, MNIST_PIXELS).init(device));
        Self {
            encoder,
            decoder,
            activation: Gelu::new(),
        }
    }

    /// `[batch, 784]` -> `[batch, 784]` reconstruction.
    ///
    /// No activation on the final layer. The inputs are normalised rather than
    /// bounded to `[0, 1]`, so squashing the output would cap the
    /// reconstruction below the range of its own target and put a floor under
    /// the loss that no amount of training could cross.
    pub fn forward(&self, pixels: Tensor<2>) -> Tensor<2> {
        let mut y = pixels;
        for layer in &self.encoder {
            y = self.activation.forward(layer.forward(y));
        }
        let last = self.decoder.len() - 1;
        for (index, layer) in self.decoder.iter().enumerate() {
            y = layer.forward(y);
            if index != last {
                y = self.activation.forward(y);
            }
        }
        y
    }
}
