//! Branching and similarity MNIST trainable models (Contrastive, GEMM tower, MoE).

use super::define_vision_classifiers::{MNIST_CLASSES, MNIST_PIXELS};
use burn::nn::{Gelu, Linear, LinearConfig, Relu};
use burn::prelude::*;
use burn::tensor::activation::softmax;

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
