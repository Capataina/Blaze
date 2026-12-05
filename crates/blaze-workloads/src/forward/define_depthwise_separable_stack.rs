//! A MobileNet-style depthwise-separable convolution stack — two memory-bound
//! stages with nothing compute-bound between them for fusion to compete
//! against.
//!
//! # Why this specific shape
//!
//! `squeeze_excitation/` and `group_norm/` were built to test whether an
//! **interior** optimum reproduces outside attention. This family targets the
//! opposite endpoint: a shape where the literature reports **full fusion**
//! winning outright, so the 4/4/4 matrix's "full fusion wins" row gets a
//! second member alongside the elementwise chain rather than resting on one
//! instance.
//!
//! ```text
//!   depthwise 3x3  ──▶  pointwise 1x1  ──▶  relu
//!        │                    │
//!   one filter PER        C -> C mixing
//!   channel — memory-     across channels,
//!   bound, almost no      also memory-bound
//!   arithmetic intensity  at 1x1
//! ```
//!
//! Both stages are memory-bound rather than compute-bound — a depthwise
//! convolution does almost no arithmetic per byte moved, since each output
//! channel depends on exactly one input channel, and a 1x1 pointwise
//! convolution is a matmul over channels with no spatial reduction to hide
//! behind. Fusing the two deletes the depthwise stage's entire output tensor
//! from memory traffic rather than writing it out and reading it back for the
//! pointwise stage, which is a textbook fusion win.
//!
//! **Status: High confidence.** The 2026-08-24 research packet grades this
//! candidate "High — ACM 2024
//! (<https://dl.acm.org/doi/fullHtml/10.1145/3677333.3678153>)", citing
//! measured evidence that depthwise-separable fusion wins because both stages
//! are memory-bound and fusing deletes the depthwise intermediate entirely.
//!
//! # Construction: shares the depthwise-conv idiom `squeeze_excitation/`
//! # already solved
//!
//! `groups = channels` on a `Conv2d` makes it genuinely depthwise — every
//! channel gets its own filter rather than mixing across channels — which is
//! what makes the stage memory-bound rather than compute-bound. This is the
//! same construction `squeeze_excitation/`'s expand-depthwise stage uses; see
//! that file for the reasoning behind picking convolutions over a reshape-plus-
//! `Linear` encoding.
//!
//! **No residual add.** Real MobileNetV1 depthwise-separable blocks do not
//! carry one (that is MobileNetV2's inverted-residual variant, a different
//! shape). This family stays the plain form: depthwise, pointwise, activation,
//! repeated, so the graph poses only the two-memory-bound-stages question and
//! nothing else.
//!
//! # The graph
//!
//! ```text
//!             input [batch, C, H, W]
//!                    │
//!    ╔═══════════════▼═══════════════════════╗
//!    ║  block                       × depth  ║
//!    ║                                       ║
//!    ║  ┌──────────────┐                     ║
//!    ║  │ depthwise 3x3│  groups = C, memory- ║
//!    ║  └──────┬───────┘  bound               ║
//!    ║  ┌──────▼───────┐                     ║
//!    ║  │ pointwise 1x1│  C -> C, also        ║
//!    ║  └──────┬───────┘  memory-bound        ║
//!    ║  ┌──────▼───────┐                     ║
//!    ║  │     ReLU     │                     ║
//!    ║  └──────┬───────┘                     ║
//!    ╚═════════▼═════════════════════════════╝
//!                    │
//!                    ▼
//!            output [batch, C, H, W]
//! ```

use burn::nn::{
    PaddingConfig2d, Relu,
    conv::{Conv2d, Conv2dConfig},
};
use burn::prelude::*;

/// How the stack is shaped. Every field is an experiment variable.
#[derive(Debug, Clone)]
pub struct DepthwiseSeparableShape {
    pub batch: usize,
    /// Square spatial side length, held constant through the stack — there is
    /// no pooling here, so depth does not shrink the feature map.
    pub size: usize,
    /// Channels entering and leaving every block. Constant, since neither
    /// stage in a depthwise-separable block changes channel count on its own.
    pub channels: usize,
    pub depth: usize,
}

impl Default for DepthwiseSeparableShape {
    fn default() -> Self {
        // Sized so one forward pass lands in the low milliseconds on an M5,
        // in the same range as squeeze_excitation/ and group_norm/ so the
        // three convolutional candidates are comparable without rescaling.
        Self {
            batch: 32,
            size: 32,
            channels: 32,
            depth: 4,
        }
    }
}

impl DepthwiseSeparableShape {
    pub fn describe(&self) -> String {
        format!(
            "[{}x{}x{}x{}] -> (depthwise3x3->pointwise1x1->relu) x{}",
            self.batch, self.channels, self.size, self.size, self.depth
        )
    }

    /// Operations per forward pass at the level Burn's fusion engine sees
    /// them.
    pub fn op_count(&self) -> usize {
        // per block: depthwise conv + bias, pointwise conv + bias, relu.
        self.depth * 5
    }

    pub fn init(&self, device: &Device) -> DepthwiseSeparableStack {
        DepthwiseSeparableStack {
            blocks: (0..self.depth)
                .map(|_| DepthwiseSeparableBlock {
                    // groups == channels: every channel is its own
                    // convolution, which is what makes the stage
                    // memory-bound rather than compute-bound.
                    depthwise: Conv2dConfig::new([self.channels, self.channels], [3, 3])
                        .with_groups(self.channels)
                        .with_padding(PaddingConfig2d::Same)
                        .init(device),
                    pointwise: Conv2dConfig::new([self.channels, self.channels], [1, 1])
                        .init(device),
                    activation: Relu::new(),
                })
                .collect(),
        }
    }
}

pub struct DepthwiseSeparableBlock {
    depthwise: Conv2d,
    pointwise: Conv2d,
    activation: Relu,
}

pub struct DepthwiseSeparableStack {
    blocks: Vec<DepthwiseSeparableBlock>,
}

impl DepthwiseSeparableStack {
    /// # Shapes
    ///   - input  `[batch, C, H, W]`
    ///   - output `[batch, C, H, W]`
    pub fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let mut y = x;
        for block in &self.blocks {
            let depthwise_out = block.depthwise.forward(y);
            let pointwise_out = block.pointwise.forward(depthwise_out);
            y = block.activation.forward(pointwise_out);
        }
        y
    }
}
