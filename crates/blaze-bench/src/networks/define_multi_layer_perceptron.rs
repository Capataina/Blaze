//! The MLP under test.
//!
//! # Why this is a residual stack rather than three chained matmuls
//!
//! The first version of this workload was `matmul -> relu -> matmul -> relu ->
//! matmul`. Five operations. It ran, and it measured something, but it was the
//! wrong instrument for the question: a five-operation chain has almost no
//! legal partitions, so there was nothing for a plan chooser to choose between.
//! Worse, it was matmul-dominated — the elementwise work was so small relative
//! to the matmuls that fusing it changed the total by about 1%, which caps the
//! headroom any plan chooser could ever recover at about 1%.
//!
//! This version is built to have a plan space. Each block contributes:
//!
//! ```text
//!   LayerNorm   a REDUCTION — the hardest fusion boundary, because a
//!               reduction needs every element before it can emit one
//!   Linear      matmul + bias add — the bias is a fusable epilogue
//!   Gelu        a multi-operation elementwise chain, the easiest thing to
//!               fuse and the thing most worth fusing
//!   Linear      the projection back down
//!   residual +  a JOIN — two live values meeting, which constrains how the
//!               graph either side of it may be cut
//! ```
//!
//! # The graph, as Burn's fusion engine sees it
//!
//! ```text
//!                     input  [batch, 784]
//!                          │
//!                    ┌─────▼─────┐
//!                    │   embed   │   Linear  784 → width
//!                    └─────┬─────┘
//!                          │
//!    ╔═════════════════════▼═════════════════════╗
//!    ║   residual block                × depth   ║
//!    ║                                           ║
//!    ║         x ────────────────────────┐       ║
//!    ║         │                         │       ║
//!    ║   ┌─────▼──────┐                  │       ║
//!    ║   │ LayerNorm  │  REDUCTION       │       ║
//!    ║   └─────┬──────┘  (mean, var,     │       ║
//!    ║         │          then scale)    │       ║
//!    ║   ┌─────▼──────┐                  │       ║
//!    ║   │ project_up │  matmul + bias   │       ║
//!    ║   │ w → w*exp  │                  │       ║
//!    ║   └─────┬──────┘                  │       ║
//!    ║   ┌─────▼──────┐                  │       ║
//!    ║   │    Gelu    │  ~5 elementwise  │       ║
//!    ║   └─────┬──────┘   ops in a chain │       ║
//!    ║   ┌─────▼──────┐                  │       ║
//!    ║   │project_down│  matmul + bias   │       ║
//!    ║   │ w*exp → w  │                  │       ║
//!    ║   └─────┬──────┘                  │       ║
//!    ║         │                         │       ║
//!    ║        (+)◄──────────────────────-┘       ║
//!    ║         │        JOIN                     ║
//!    ╚═════════▼═════════════════════════════════╝
//!                          │
//!                    ┌─────▼─────┐
//!                    │   head    │   Linear  width → classes
//!                    └─────┬─────┘
//!                          │
//!                    output [batch, classes]
//! ```
//!
//! # Where the plan choices actually are
//!
//! Every arrow above is a place the graph *could* be cut, and each cut is a
//! kernel boundary. The interesting ones are marked below — these are what an
//! intermediate plan differs from both endpoints on:
//!
//! ```text
//!   LayerNorm ──┬── project_up ──┬── Gelu ──┬── project_down ──┬── (+)
//!               │                │          │                  │
//!             cut A            cut B      cut C              cut D
//!
//!   fuse nothing     A B C D all cut     → Burn's `max_explorations = 0`
//!   fuse everything  no cuts at all      → what Burn picks today, always
//!   INTERMEDIATE     e.g. cut A only, or cut A and D, or cut C only
//!                    ↑ this is the space the whole project is about, and
//!                      nothing in Burn can currently express a point in it
//! ```
//!
//! Cut C is the one worth watching. Fusing `Gelu` into `project_up`'s epilogue
//! keeps a whole `[batch, width*expansion]` intermediate in registers instead
//! of writing it to memory — which is the single largest tensor in the block,
//! and therefore both the biggest possible win and the biggest possible source
//! of register pressure. Whether it pays is exactly the shape-dependent
//! question Burn's cost model cannot see, because it counts operations rather
//! than bytes.
//!
//! Depth multiplies those choice points. A stack of `depth` blocks has many
//! more legal partitions than one block does, which is the entire point: we
//! are hunting for an *intermediate* partition that beats both "fuse
//! everything" and "fuse nothing", and an intermediate cannot exist in a graph
//! with no middle.
//!
//! # Shapes, and why the widths are what they are
//!
//! Widths deliberately straddle powers of two. Vectorisation and alignment
//! assumptions change at those boundaries, and CubeCL's autotune cache buckets
//! dimensions to powers of a base — so a width of 1025 may be served by a
//! kernel tuned at 1024. Those are the shapes most likely to expose a fusion
//! decision that was made blind to shape, which is every fusion decision Burn
//! currently makes.

use burn::nn::{Gelu, LayerNorm, LayerNormConfig, Linear, LinearConfig};
use burn::prelude::*;

/// One residual block: norm, project up, activate, project down, add back.
///
/// This is the standard feed-forward block shape used by essentially every
/// modern architecture, which matters for the write-up — a result on a
/// contrived graph persuades nobody, and this is the graph real models run.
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

/// A deep, wide MLP: an input projection, a stack of residual blocks, and a
/// classification head.
#[derive(Module, Debug)]
pub struct MultiLayerPerceptron {
    embed: Linear,
    blocks: Vec<ResidualFeedForwardBlock>,
    head: Linear,
}

/// How the network is shaped. Every field is an experiment variable — depth and
/// width are what move the size of the plan space, and `expansion` is what
/// moves the ratio of elementwise work to matmul work, which is what decides
/// whether fusion is worth anything at all on this graph.
#[derive(Debug, Clone)]
pub struct MultiLayerPerceptronShape {
    pub input_features: usize,
    pub width: usize,
    pub expansion: usize,
    pub depth: usize,
    pub classes: usize,
}

impl Default for MultiLayerPerceptronShape {
    fn default() -> Self {
        // MNIST-shaped input by default, so the same network definition serves
        // both the timing runs and the numerical-equivalence check without
        // being redefined in two places and drifting apart.
        Self {
            input_features: 28 * 28,
            width: 1024,
            expansion: 4,
            depth: 8,
            classes: 10,
        }
    }
}

impl MultiLayerPerceptronShape {
    pub fn describe(&self) -> String {
        format!(
            "{} -> [{} x{} residual block]x{} -> {}",
            self.input_features, self.width, self.expansion, self.depth, self.classes
        )
    }

    /// Operations per forward pass, counted at the level Burn's fusion engine
    /// sees them. Reported so the plan space's size is visible in the output
    /// rather than implied — a reader should not have to trust that "deeper"
    /// actually produced more to fuse.
    pub fn approximate_op_count(&self) -> usize {
        // per block: layernorm (~4 ops), 2 matmuls, 2 bias adds, gelu (~5 ops),
        // residual add. Plus the embed and head matmuls with their biases.
        self.depth * 14 + 4
    }

    pub fn init(&self, device: &Device) -> MultiLayerPerceptron {
        MultiLayerPerceptron {
            embed: LinearConfig::new(self.input_features, self.width).init(device),
            blocks: (0..self.depth)
                .map(|_| ResidualFeedForwardBlock::new(self.width, self.expansion, device))
                .collect(),
            head: LinearConfig::new(self.width, self.classes).init(device),
        }
    }
}

impl MultiLayerPerceptron {
    /// # Shapes
    ///   - input  `[batch, input_features]`
    ///   - output `[batch, classes]`
    pub fn forward(&self, x: Tensor<2>) -> Tensor<2> {
        let mut y = self.embed.forward(x);
        for block in &self.blocks {
            y = block.forward(y);
        }
        self.head.forward(y)
    }
}
