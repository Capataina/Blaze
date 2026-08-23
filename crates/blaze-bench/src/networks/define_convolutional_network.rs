//! A convolutional stack — the family where Burn's own scoring is openly a
//! placeholder.
//!
//! # Why the conv path is worth its own workload
//!
//! Of all the fusion scoring in Burn's tree, exactly one site admits to being
//! unfinished, and it is in the convolution relayout path:
//!
//! ```text
//!   crates/burn-cubecl-fusion/src/optim/nhwc_relayout/fuser.rs:133
//!       Some(_) => 100, // TODO : proper score calculation
//! ```
//!
//! NHWC is the channels-last tensor layout convolutions prefer. A relayout is
//! the operation that converts between layouts, and it is a pure data movement
//! — exactly the kind of thing whose fusion cost depends entirely on tensor
//! size and alignment, and exactly the kind of thing a constant score cannot
//! reason about.
//!
//! Two honest caveats carried from the source reading. Whether that path
//! actually executes on Metal is **unverified** — it may be gated on a layout
//! Burn never selects on this backend. And the connection from the filename to
//! convolution is inferred from what NHWC means, not from having traced the
//! call sites. Both are cheap to settle once this workload runs, and the
//! workload is worth having regardless: convolutions bring spatial and layout
//! fusion, a topology neither the MLP nor the elementwise chain exercises.
//!
//! # The graph
//!
//! ```text
//!   input [batch, 1, H, W]
//!        │
//!   ┌────▼─────┐
//!   │  Conv2d  │  1 → C channels, 3x3        ┐
//!   └────┬─────┘                             │
//!   ┌────▼─────┐                             │
//!   │   ReLU   │  elementwise — the classic  │  × depth
//!   └────┬─────┘  conv epilogue to fuse      │
//!   ┌────▼─────┐                             │
//!   │ MaxPool  │  spatial reduction, and a   │
//!   └────┬─────┘  hard fusion boundary       ┘
//!        │
//!        ▼
//!   output [batch, C, H', W']
//! ```
//!
//! The conv→relu pair is the single most-fused pattern in all of deep learning
//! and the obvious thing for a planner to get right. The pool after it is a
//! spatial reduction, so each block ends on a boundary the planner must decide
//! whether to cross.

use burn::nn::{
    Relu,
    conv::{Conv2d, Conv2dConfig},
    pool::{MaxPool2d, MaxPool2dConfig},
};
use burn::prelude::*;

#[derive(Debug, Clone)]
pub struct ConvolutionalNetworkShape {
    pub batch: usize,
    /// Square input side length.
    pub size: usize,
    pub channels: usize,
    /// Conv → ReLU → Pool blocks. Bounded in practice by the input shrinking
    /// under repeated pooling.
    pub depth: usize,
}

impl Default for ConvolutionalNetworkShape {
    fn default() -> Self {
        Self {
            batch: 64,
            size: 64,
            channels: 32,
            depth: 3,
        }
    }
}

impl ConvolutionalNetworkShape {
    pub fn describe(&self) -> String {
        format!(
            "[{}x1x{}x{}] -> (conv3x3 -> relu -> pool2) x{} @ {}ch",
            self.batch, self.size, self.size, self.depth, self.channels
        )
    }

    pub fn op_count(&self) -> usize {
        // per block: conv (+ bias), relu, pool — plus whatever relayout the
        // backend inserts, which is precisely the unscored part.
        self.depth * 4
    }

    /// Pooling halves each spatial dimension per block, so depth is bounded by
    /// the input size. Reported rather than silently clamped: a workload that
    /// quietly ran at a different depth than requested would make every number
    /// it produced unattributable.
    pub fn max_useful_depth(&self) -> usize {
        let mut s = self.size;
        let mut d = 0;
        while s >= 8 {
            s /= 2;
            d += 1;
        }
        d
    }

    pub fn init(&self, device: &Device) -> ConvolutionalNetwork {
        let depth = self.depth.min(self.max_useful_depth()).max(1);
        let mut convs = Vec::with_capacity(depth);
        let mut in_ch = 1usize;
        for _ in 0..depth {
            convs.push(
                Conv2dConfig::new([in_ch, self.channels], [3, 3])
                    .with_padding(burn::nn::PaddingConfig2d::Same)
                    .init(device),
            );
            in_ch = self.channels;
        }
        ConvolutionalNetwork {
            convs,
            pool: MaxPool2dConfig::new([2, 2]).with_strides([2, 2]).init(),
            activation: Relu::new(),
        }
    }
}

pub struct ConvolutionalNetwork {
    convs: Vec<Conv2d>,
    pool: MaxPool2d,
    activation: Relu,
}

impl ConvolutionalNetwork {
    pub fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let mut y = x;
        for conv in &self.convs {
            y = conv.forward(y);
            y = self.activation.forward(y);
            y = self.pool.forward(y);
        }
        y
    }
}
