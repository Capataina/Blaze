//! A GroupNorm tower — normalisation statistics computed live in the graph,
//! feeding a broadcast back over every element they were computed from.
//!
//! # Why this specific shape
//!
//! AStitch (ASPLOS '22) names reduce-then-broadcast as one of exactly two
//! patterns production compilers mishandle, and says they fail it in both
//! directions: either redundantly recomputing the reduction for every consumer,
//! or refusing to fuse across it at all. Neither endpoint is right, which is
//! another way of saying the optimum is in the middle — the thing this project
//! exists to look for.
//!
//! Normalisation is the purest instance of that pattern in everyday deep
//! learning. The statistics are a reduction over the feature and spatial axes;
//! the normalise-scale-shift that consumes them is a broadcast back over every
//! one of those axes. Between them sits the hardest legal fusion boundary there
//! is, and around them sits ordinary convolution work.
//!
//! ```text
//!   x ──┬──────────────────────────────┐
//!       │                              │
//!       ▼                              │
//!    mean over the group         (every element is
//!       │                         needed before the
//!       ▼                         first output exists)
//!    variance over the group           │
//!       │                              │
//!       └──────────▶ normalise ◄───────┘
//!                        │      BROADCAST back over
//!                        ▼      every element
//! ```
//!
//! **Status: medium confidence, and the citation is narrower than the claim.**
//! The 2026-08-24 research packet grades this "medium — AStitch names exactly
//! this pattern", and attaches a caveat this file inherits: AStitch frames
//! reduce-then-broadcast as a compiler defect fixable by better codegen, and
//! never tests whether an externally *measured* partition beats a compiler's
//! best static choice. It is evidence that the diagnosed problem is real. It is
//! not evidence that measurement is the fix.
//!
//! # Why the statistics are hand-rolled rather than `nn::BatchNorm`
//!
//! This is the load-bearing construction decision, and getting it wrong would
//! have produced a workload that looks right and poses nothing.
//!
//! A normalisation layer in **inference mode** does not reduce. It reads
//! statistics accumulated during training out of a stored buffer and applies
//! them as a plain affine scale — so the reduction, which is the entire reason
//! this workload exists, would simply not appear in the operation graph. The
//! fusion engine would see a chain of elementwise work with no boundary in it,
//! and the experiment would be measuring the wrong graph while reporting
//! confident numbers about it.
//!
//! So the statistics are computed from the activations on every forward pass,
//! with tensor operations, in the graph. That is training-mode behaviour, and
//! it is what puts the reduction where the planner has to make a decision about
//! it. Every operation below is one the fusion engine can see and reason about.
//!
//! # The graph
//!
//! ```text
//!               input [batch, C, H, W]
//!                      │
//!    ╔═════════════════▼══════════════════════════════╗
//!    ║  block                              × depth    ║
//!    ║                                                ║
//!    ║       x ────────────────────────────────┐      ║
//!    ║       │                                 │      ║
//!    ║ ┌─────▼──────┐                          │      ║
//!    ║ │ conv 3x3   │  C → C, Same padding     │      ║
//!    ║ └─────┬──────┘                          │      ║
//!    ║ ┌─────▼──────┐                          │      ║
//!    ║ │  reshape   │  [b,C,H,W] → [b,g,chunk] │      ║
//!    ║ └─────┬──────┘                          │      ║
//!    ║       ├───────────────┐                 │      ║
//!    ║       │         ┌─────▼──────┐          │      ║
//!    ║       │         │ mean over  │ REDUCE   │      ║
//!    ║       │         │  the group │ [b,g,1]  │      ║
//!    ║       │         └─────┬──────┘          │      ║
//!    ║      (−)◄─────────────┘  BROADCAST      │      ║
//!    ║       │                                 │      ║
//!    ║    centred ──┬──────────────┐           │      ║
//!    ║       │      │        ┌─────▼──────┐    │      ║
//!    ║       │      │        │  mean of   │ REDUCE   ║
//!    ║       │      │        │  squares   │ [b,g,1]  ║
//!    ║       │      │        └─────┬──────┘    │      ║
//!    ║       │      │        ┌─────▼──────┐    │      ║
//!    ║       │      │        │ sqrt(v+eps)│    │      ║
//!    ║       │      │        └─────┬──────┘    │      ║
//!    ║      (÷)◄────┴──────────────┘ BROADCAST │      ║
//!    ║       │                                 │      ║
//!    ║ ┌─────▼──────┐                          │      ║
//!    ║ │  reshape   │  back to [b,C,H,W]       │      ║
//!    ║ └─────┬──────┘                          │      ║
//!    ║ ┌─────▼──────┐                          │      ║
//!    ║ │ ×γ +β      │  per-channel [1,C,1,1],  │      ║
//!    ║ └─────┬──────┘  BROADCAST over b,H,W    │      ║
//!    ║ ┌─────▼──────┐                          │      ║
//!    ║ │    ReLU    │                          │      ║
//!    ║ └─────┬──────┘                          │      ║
//!    ║      (+)◄───────────────────────────────┘      ║
//!    ║       │        JOIN                            ║
//!    ╚═══════▼════════════════════════════════════════╝
//!                      │
//!                      ▼
//!             output [batch, C, H, W]
//! ```
//!
//! Two reductions per block, not one, and the second consumes the first's
//! broadcast output. That is the AStitch pattern at its sharpest: a planner
//! that fuses greedily across both keeps the whole centred tensor live across
//! the second reduction, and a planner that refuses to fuse either pays for
//! three full round trips through memory.

use burn::nn::{
    PaddingConfig2d, Relu,
    conv::{Conv2d, Conv2dConfig},
};
use burn::prelude::*;
use burn::tensor::Distribution;

/// How the tower is shaped. Every field is an experiment variable.
#[derive(Debug, Clone)]
pub struct GroupNormTowerShape {
    pub batch: usize,
    /// Square spatial side length. No pooling, so it is constant through the
    /// stack and depth does not shrink the feature map.
    pub size: usize,
    /// Channels, constant so the residual add needs no projection shortcut.
    pub channels: usize,
    /// Normalisation groups. This is the knob that moves the *shape* of the
    /// reduction without moving the amount of work around it: one group is a
    /// LayerNorm over the whole feature map, `channels` groups is an
    /// InstanceNorm, and everything between is a GroupNorm.
    pub groups: usize,
    pub depth: usize,
    /// Added inside the square root for numerical stability.
    pub epsilon: f32,
}

impl Default for GroupNormTowerShape {
    fn default() -> Self {
        // Sized so one forward pass lands in the low milliseconds on an M5, in
        // the same range as the SE stack so the two are comparable without
        // rescaling.
        Self {
            batch: 32,
            size: 32,
            channels: 32,
            groups: 8,
            depth: 4,
            epsilon: 1e-5,
        }
    }
}

impl GroupNormTowerShape {
    /// Elements per group, per sample — the length of one reduction.
    pub fn group_extent(&self) -> usize {
        (self.channels / self.groups) * self.size * self.size
    }

    pub fn describe(&self) -> String {
        format!(
            "[{}x{}x{}x{}] -> (conv3x3 -> groupnorm[{} groups, {} elems each] -> relu + residual) x{}",
            self.batch,
            self.channels,
            self.size,
            self.size,
            self.groups,
            self.group_extent(),
            self.depth
        )
    }

    /// Operations per forward pass at the level Burn's fusion engine sees them.
    pub fn op_count(&self) -> usize {
        // per block: conv + bias, reshape, mean reduction, subtract, square,
        // second mean reduction, add epsilon, sqrt, divide, reshape back,
        // scale, shift, relu, residual add.
        self.depth * 14
    }

    /// Reject a shape that cannot be built, with the numbers in the message.
    ///
    /// Grouped normalisation has a real divisibility constraint, and a silent
    /// clamp would leave a run reporting timings for a grouping nobody chose.
    /// The closed-enum philosophy applies here too: fail loudly, name the
    /// values, do not guess on the operator's behalf.
    pub fn validate(&self) -> Result<(), String> {
        if self.groups == 0 || self.depth == 0 {
            return Err(format!(
                "groups and depth must be non-zero (groups={}, depth={})",
                self.groups, self.depth
            ));
        }
        if !self.channels.is_multiple_of(self.groups) {
            return Err(format!(
                "channels({}) must divide evenly into groups({}) — remainder {}",
                self.channels,
                self.groups,
                self.channels % self.groups
            ));
        }
        Ok(())
    }

    pub fn init(&self, device: &Device) -> GroupNormTower {
        if let Err(why) = self.validate() {
            panic!("invalid group-norm tower shape: {why}");
        }
        GroupNormTower {
            blocks: (0..self.depth)
                .map(|_| GroupNormBlock {
                    conv: Conv2dConfig::new([self.channels, self.channels], [3, 3])
                        .with_padding(PaddingConfig2d::Same)
                        .init(device),
                    // Plain tensors rather than registered parameters: this
                    // project runs forward-only with no autodiff, and the
                    // elementwise chain already establishes the idiom. Their
                    // shape is what matters — [1, C, 1, 1] broadcasts across
                    // batch and both spatial axes.
                    gamma: Tensor::<4>::random(
                        [1, self.channels, 1, 1],
                        Distribution::Default,
                        device,
                    ),
                    beta: Tensor::<4>::random(
                        [1, self.channels, 1, 1],
                        Distribution::Default,
                        device,
                    ),
                })
                .collect(),
            activation: Relu::new(),
            groups: self.groups,
            epsilon: self.epsilon,
        }
    }
}

pub struct GroupNormBlock {
    conv: Conv2d,
    gamma: Tensor<4>,
    beta: Tensor<4>,
}

pub struct GroupNormTower {
    blocks: Vec<GroupNormBlock>,
    activation: Relu,
    groups: usize,
    epsilon: f32,
}

impl GroupNormTower {
    pub fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let mut y = x;
        for block in &self.blocks {
            let residual = y.clone();
            let convolved = block.conv.forward(y);

            let [batch, channels, height, width] = convolved.dims();
            let extent = (channels / self.groups) * height * width;

            // Fold the group's channels and both spatial axes into one, so the
            // statistics are a single reduction over the last dimension.
            let grouped = convolved.reshape([batch, self.groups, extent]);

            // First reduction, then broadcast back to centre the group.
            let mean = grouped.clone().mean_dim(2);
            let centred = grouped - mean;

            // Second reduction, consuming the first's broadcast output.
            //
            // Written as the mean of the squared deviations rather than as a
            // library `var` call, deliberately: the point of this workload is
            // that the fusion engine sees reduce → broadcast → reduce →
            // broadcast as separate operations it must decide how to cut. A
            // single fused library call would hide exactly the boundary being
            // measured.
            let variance = centred.clone().powf_scalar(2.0).mean_dim(2);
            let normalised = centred / variance.add_scalar(self.epsilon).sqrt();

            let restored = normalised.reshape([batch, channels, height, width]);
            let scaled = restored * block.gamma.clone() + block.beta.clone();

            y = self.activation.forward(scaled) + residual;
        }
        y
    }
}
