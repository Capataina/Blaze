//! Squeeze-and-Excitation inside an MBConv block — attention's reduce-then-
//! broadcast boundary, in convolutional clothing.
//!
//! # Why this specific shape
//!
//! This project's one proven interior optimum is attention's, and the
//! mechanism behind it is not "attention". It is a **reduction sitting inside
//! an otherwise fusable chain**: a reduction cannot emit its first output until
//! it has consumed its last input, so fusing across it forces the whole
//! intermediate to stay live, which is the textbook place for register pressure
//! to bite.
//!
//! If that mechanism is the real cause, it should reproduce anywhere the same
//! shape appears — including in a graph made of convolutions rather than
//! matmuls. Squeeze-and-Excitation is exactly that shape:
//!
//! ```text
//!   global avg pool  ──▶  FC  ──▶  sigmoid  ──▶  scale
//!         │                                        │
//!     REDUCTION over every spatial position     BROADCAST back
//!     (needs the whole feature map before       over every spatial
//!      it can emit one number per channel)      position
//! ```
//!
//! The squeeze collapses `[b, c, h, w]` to `[b, c, 1, 1]` and the excite
//! multiplies it straight back out again. Between them sits a chain that a
//! maximally-fusing planner will want to swallow whole, and either side of them
//! sits ordinary convolution work it also wants. Where to cut is exactly the
//! question Burn's greedy merger never asks.
//!
//! **Status: mechanistic inference, not citation.** The 2026-08-24 research
//! packet grades this "speculative but mechanistically strong" — it is derived
//! from this project's own attention result plus AStitch's pattern taxonomy,
//! and no paper measuring SE fusion partitions was found. The packet notes that
//! measuring it here would itself be a small novel result. It is not evidence
//! of anything until it has been classified, and it has not been.
//!
//! # The graph
//!
//! ```text
//!                 input [batch, C, H, W]
//!                        │
//!    ╔═══════════════════▼═══════════════════════════════╗
//!    ║  MBConv block                          × depth    ║
//!    ║                                                   ║
//!    ║        x ──────────────────────────────────┐      ║
//!    ║        │                                   │      ║
//!    ║  ┌─────▼──────┐                            │      ║
//!    ║  │ expand 1x1 │  C → C·e, pointwise        │      ║
//!    ║  └─────┬──────┘                            │      ║
//!    ║  ┌─────▼──────┐                            │      ║
//!    ║  │ depthwise  │  3x3, groups = C·e, so     │      ║
//!    ║  │    3x3     │  every channel is its own  │      ║
//!    ║  └─────┬──────┘  convolution               │      ║
//!    ║  ┌─────▼──────┐                            │      ║
//!    ║  │    ReLU    │  the classic conv epilogue │      ║
//!    ║  └─────┬──────┘                            │      ║
//!    ║        ├──────────────┐                    │      ║
//!    ║        │        ┌─────▼──────┐             │      ║
//!    ║        │        │ avg over   │  REDUCTION  │      ║
//!    ║        │        │  H and W   │  [b,ce,1,1] │      ║
//!    ║        │        └─────┬──────┘             │      ║
//!    ║        │        ┌─────▼──────┐             │      ║
//!    ║        │        │ 1x1 ce→ce/r│  squeeze    │      ║
//!    ║        │        └─────┬──────┘             │      ║
//!    ║        │        ┌─────▼──────┐             │      ║
//!    ║        │        │    ReLU    │             │      ║
//!    ║        │        └─────┬──────┘             │      ║
//!    ║        │        ┌─────▼──────┐             │      ║
//!    ║        │        │ 1x1 ce/r→ce│  excite     │      ║
//!    ║        │        └─────┬──────┘             │      ║
//!    ║        │        ┌─────▼──────┐             │      ║
//!    ║        │        │  sigmoid   │             │      ║
//!    ║        │        └─────┬──────┘             │      ║
//!    ║        │              │                    │      ║
//!    ║       (×)◄────────────┘  BROADCAST         │      ║
//!    ║        │   [b,ce,1,1] over [b,ce,h,w]      │      ║
//!    ║  ┌─────▼──────┐                            │      ║
//!    ║  │project 1x1 │  C·e → C, back to residual │      ║
//!    ║  └─────┬──────┘  width                     │      ║
//!    ║        │                                   │      ║
//!    ║       (+)◄─────────────────────────────────┘      ║
//!    ║        │        JOIN                              ║
//!    ╚════════▼══════════════════════════════════════════╝
//!                        │
//!                        ▼
//!                output [batch, C, H, W]
//! ```
//!
//! # Two deliberate construction choices
//!
//! **Channel count is held constant across blocks**, so the residual add is
//! always legal without a projection shortcut. Depth then does exactly one
//! thing — it multiplies the number of reduce-then-broadcast boundaries, which
//! is what the plan space here is made of. A depth that also changed widths
//! would confound the two.
//!
//! **The squeeze and excite stages are 1x1 convolutions rather than a reshape
//! plus `Linear`.** Both are the same arithmetic and real SE implementations
//! use either. Convolutions keep the whole block four-dimensional, which keeps
//! reshape operations out of the operation graph the fusion engine sees —
//! and the graph the engine sees is the entire experiment.

use burn::nn::{
    PaddingConfig2d, Relu,
    conv::{Conv2d, Conv2dConfig},
};
use burn::prelude::*;
use burn::tensor::activation::sigmoid;

/// How the stack is shaped. Every field is an experiment variable.
#[derive(Debug, Clone)]
pub struct SqueezeExcitationShape {
    pub batch: usize,
    /// Square spatial side length, held constant through the stack — there is
    /// no pooling here, so depth does not shrink the feature map.
    pub size: usize,
    /// Channels entering and leaving each block. Constant so the residual add
    /// needs no projection shortcut.
    pub channels: usize,
    /// Inverted-bottleneck expansion ratio. This is the knob that moves the
    /// ratio of pointwise work to depthwise work, and therefore how much there
    /// is worth fusing either side of the squeeze.
    pub expansion: usize,
    /// Squeeze ratio: the SE bottleneck is `channels * expansion / reduction`.
    pub reduction: usize,
    pub depth: usize,
}

impl Default for SqueezeExcitationShape {
    fn default() -> Self {
        // Sized so one forward pass lands in the low milliseconds on an M5 —
        // large enough that the fixed per-iteration overhead is not a visible
        // fraction of it, small enough that a smoke run is seconds.
        Self {
            batch: 32,
            size: 32,
            channels: 32,
            expansion: 4,
            reduction: 4,
            depth: 4,
        }
    }
}

impl SqueezeExcitationShape {
    /// Channels inside the inverted bottleneck.
    pub fn expanded_channels(&self) -> usize {
        self.channels * self.expansion
    }

    /// Channels at the narrowest point of the SE branch.
    pub fn squeezed_channels(&self) -> usize {
        self.expanded_channels() / self.reduction
    }

    pub fn describe(&self) -> String {
        format!(
            "[{}x{}x{}x{}] -> (expand->dw3x3->SE[pool->{}->scale]->project + residual) x{}",
            self.batch,
            self.channels,
            self.size,
            self.size,
            self.squeezed_channels(),
            self.depth
        )
    }

    /// Operations per forward pass at the level Burn's fusion engine sees them.
    /// Reported so the size of the plan space is visible rather than implied.
    pub fn op_count(&self) -> usize {
        // per block: expand conv + bias, depthwise conv + bias, relu,
        // 2 spatial mean reductions, 2 SE convs + biases, relu, sigmoid,
        // broadcast multiply, project conv + bias, residual add.
        self.depth * 16
    }

    /// Reject a shape that cannot be built, with the numbers in the message.
    ///
    /// A silent clamp here would be worse than a crash: the run would produce
    /// perfectly plausible timings for a network nobody asked for, and nothing
    /// downstream would ever reveal which one had been measured.
    pub fn validate(&self) -> Result<(), String> {
        if self.expansion == 0 || self.reduction == 0 || self.depth == 0 {
            return Err(format!(
                "expansion, reduction and depth must all be non-zero \
                 (expansion={}, reduction={}, depth={})",
                self.expansion, self.reduction, self.depth
            ));
        }
        if self.squeezed_channels() == 0 {
            return Err(format!(
                "SE bottleneck collapses to zero channels: \
                 channels({}) * expansion({}) / reduction({}) = 0",
                self.channels,
                self.expansion,
                self.reduction
            ));
        }
        Ok(())
    }

    pub fn init(&self, device: &Device) -> SqueezeExcitationStack {
        if let Err(why) = self.validate() {
            panic!("invalid squeeze-excitation shape: {why}");
        }
        let expanded = self.expanded_channels();
        let squeezed = self.squeezed_channels();

        SqueezeExcitationStack {
            blocks: (0..self.depth)
                .map(|_| MBConvBlock {
                    expand: Conv2dConfig::new([self.channels, expanded], [1, 1]).init(device),
                    // groups == channels makes this genuinely depthwise: every
                    // channel gets its own filter, which is what makes the
                    // stage memory-bound rather than compute-bound.
                    depthwise: Conv2dConfig::new([expanded, expanded], [3, 3])
                        .with_groups(expanded)
                        .with_padding(PaddingConfig2d::Same)
                        .init(device),
                    squeeze: Conv2dConfig::new([expanded, squeezed], [1, 1]).init(device),
                    excite: Conv2dConfig::new([squeezed, expanded], [1, 1]).init(device),
                    project: Conv2dConfig::new([expanded, self.channels], [1, 1]).init(device),
                })
                .collect(),
            activation: Relu::new(),
        }
    }
}

pub struct MBConvBlock {
    expand: Conv2d,
    depthwise: Conv2d,
    squeeze: Conv2d,
    excite: Conv2d,
    project: Conv2d,
}

pub struct SqueezeExcitationStack {
    blocks: Vec<MBConvBlock>,
    activation: Relu,
}

impl SqueezeExcitationStack {
    pub fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let mut y = x;
        for block in &self.blocks {
            let residual = y.clone();

            let expanded = block.expand.forward(y);
            let features = self.activation.forward(block.depthwise.forward(expanded));

            // The squeeze. Averaging over W then H collapses every spatial
            // position into one number per channel — the hard fusion boundary
            // this whole workload exists to pose.
            let pooled = features.clone().mean_dim(3).mean_dim(2);

            // The excite: a bottleneck MLP over channels, ending in a gate.
            let gate = block.squeeze.forward(pooled);
            let gate = self.activation.forward(gate);
            let gate = sigmoid(block.excite.forward(gate));

            // The broadcast back out: [b, ce, 1, 1] over [b, ce, h, w].
            let recalibrated = features * gate;

            y = block.project.forward(recalibrated) + residual;
        }
        y
    }
}
