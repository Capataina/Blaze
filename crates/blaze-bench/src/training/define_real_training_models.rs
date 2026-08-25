//! The real models — the only graphs in this project that carry a backward pass.
//!
//! Six of them as of 2026-08-25: three founding workloads, one per forward-only
//! fusion class, and three more built for the no-fusion hunt after all three of
//! the first set kept Burn's own plan under training.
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
