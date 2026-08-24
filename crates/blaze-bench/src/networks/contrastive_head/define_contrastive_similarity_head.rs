//! A contrastive similarity head — the matmul-softmax-matmul sandwich, with
//! attention's machinery removed.
//!
//! # The hypothesis ingredient this isolates
//!
//! Attention is this project's only intermediate-category member: an
//! interior partition beat both endpoints by 4.2% at 7-17x the noise band.
//! The mechanism was read as reduce-then-broadcast — a reduction between two
//! matmuls, whose intermediate must stay live if a planner fuses across it.
//!
//! But attention is not only that sandwich. It is also Q/K/V projections, a
//! per-head structure, and a `[batch, seq, seq]` score matrix. **Nothing
//! measured so far separates "the mechanism is the sandwich" from "the
//! mechanism is attention specifically"**, and the two readings license very
//! different write-ups: the first says Blaze found a general fusion policy
//! defect, the second says it found one architecture's quirk.
//!
//! This workload is the cleanest available separation of those two readings.
//! It keeps the sandwich — matmul in, softmax, matmul out — and removes every
//! other thing attention has. If an interior optimum appears here, the
//! mechanism is the sandwich and attention is one instance of it. **If it does
//! not, attention's win is narrower than this project has been reading it**,
//! and that is a result to report with the same prominence as the win. Three
//! of this folder's four 2026-08-24 candidates falsified the prediction that
//! put them there; this one is built to be equally capable of doing so.
//!
//! # What was kept and what was removed, relative to `attention/`
//!
//! ```text
//!   attention/define_attention_block.rs        this file
//!   ────────────────────────────────────────   ─────────────────────────────
//!   Q, K, V projections (3 matmuls, a JOIN)    ONE projection, no join
//!   [batch, seq, dim] 3-D tensors              [batch, width] 2-D tensors
//!   scores [batch, seq, seq], per-sample       scores [batch, batch], ACROSS
//!                                              samples — the softmax runs over
//!                                              the BATCH dimension
//!   softmax over the last (sequence) axis      softmax over dim 1 of a square
//!                                              similarity matrix
//!   output projection, no residual             projection back + residual
//!   ────────────────────────────────────────   ─────────────────────────────
//!   KEPT: matmul -> scale -> softmax -> matmul, stacked to depth
//! ```
//!
//! The kept row is the whole experiment. Everything in the left column that is
//! absent from the right is a candidate explanation for attention's win that
//! this workload eliminates if it reproduces the result.
//!
//! # Lineage, and an honest note about what the sources do not say
//!
//! **No source in `research/` — checked across four packets — directly tests
//! or states whether this mechanism is softmax-generic or attention-specific.**
//! Every extension of the mechanism beyond attention is the packets' own
//! inference, flagged as unconfirmed each time they make it. Wave 2 states the
//! mechanism generically — "a reduction whose immediate producer and immediate
//! consumer are both matmul-adjacent, elementwise-fusable regions" — and marks
//! its own standing in the same breath: "stated as inference because it is
//! drawn from four data points, not from a paper". That is the honest standing
//! of this file's justification. It is a test of an inference, not an
//! application of a finding.
//!
//! Note what those four data points are: attention, the MLP, squeeze-excitation
//! and the group-norm tower. The inference explains why the two convolutional
//! candidates plateaued — a convolution forces a block boundary regardless, so
//! their reduction added no new decision — and it predicts that a reduction
//! between two *matmuls* does add one. **This workload is the first test of
//! that prediction on a graph the inference was not drawn from**, which is the
//! only kind of test that can confirm it rather than restate it.
//!
//! One supporting mechanism *is* confirmed on this hardware, and it is the
//! reason an interior optimum is physically possible at all: Apple Tech Talk
//! 111373 states the GPU "lowers occupancy to keep registers on chip", with
//! "excessive eviction and data thrashing" past that point. That is the cost
//! curve turning over. It says nothing about which graphs sit on which side of
//! it.
//!
//! # Wave 2 deprioritised this workload, and why it is built anyway
//!
//! Recorded because a lead dropped without its reasoning gets re-argued from
//! zero. Wave 2's objection, quoted: an isolated contrastive/InfoNCE head is
//! "structurally a single matmul-sandwiched softmax, same shape as one
//! attention block, but typically appears once at the end of a graph (the loss
//! head) rather than stacked N times — so it does not pose the 'does cut count
//! grow with repetition' question... Would need to be built stacked behind a
//! real encoder backbone to be informative, at which point it is testing the
//! encoder's fusion behaviour, not the InfoNCE head's."
//!
//! The objection is real and this design answers both halves of it rather than
//! ignoring them:
//!
//!   - **On repetition.** The similarity block is stacked to `depth`, so it
//!     does pose the cut-count-versus-repetition question. Attention discovers
//!     5-8 cut points where the one-cut convolutional candidates discovered 1;
//!     whether this graph's cut count grows with depth is the screen to run
//!     before any timing is spent on it.
//!   - **On the backbone confound.** The encoder trunk is deliberately ONE
//!     layer — a single `Linear` and a `Gelu` — so the graph is dominated by
//!     the stacked sandwich rather than by the trunk. That is the direct
//!     answer to "it is testing the encoder's fusion behaviour": there is
//!     almost no encoder to test. At the default shape the trunk is roughly a
//!     twentieth of the arithmetic; the operator can shrink it further by
//!     raising depth, which moves only the sandwich.
//!
//! What survives of the objection, and is not answered: a stacked similarity
//! head is not a thing anyone deploys. This is a fusion topology, not a model,
//! which is true of every workload in this folder — but it is worth saying
//! plainly rather than letting the InfoNCE name imply more realism than the
//! graph has.
//!
//! # The graph
//!
//! ```text
//!                input [batch, width]
//!                        │
//!              ┌─────────▼─────────┐
//!              │ Linear w → w      │  the THIN encoder trunk: ONE layer,
//!              │      + Gelu       │  deliberately minimal so the graph is
//!              └─────────┬─────────┘  dominated by the sandwich below
//!                        │
//!   ╔════════════════════▼═══════════════════════════════════╗
//!   ║  similarity block                          × depth     ║
//!   ║                                                        ║
//!   ║        z [batch, width] ───────────────────────┐       ║
//!   ║             │                                  │       ║
//!   ║      ┌──────▼───────┐                          │       ║
//!   ║      │ Linear w → e │  matmul IN               │       ║
//!   ║      └──────┬───────┘                          │       ║
//!   ║             │  p [batch, embed]                │       ║
//!   ║             ├──────────────────┐               │       ║
//!   ║      ┌──────▼───────┐          │               │       ║
//!   ║      │  p @ pᵀ      │  matmul  │               │       ║
//!   ║      │              │  [batch, batch]          │       ║
//!   ║      └──────┬───────┘          │               │       ║
//!   ║      ┌──────▼───────┐          │               │       ║
//!   ║      │ × 1/√embed   │  elementwise             │       ║
//!   ║      └──────┬───────┘          │               │       ║
//!   ║      ┌──────▼───────┐          │               │       ║
//!   ║      │  softmax     │  REDUCTION over dim 1,   │       ║
//!   ║      │   over dim 1 │  i.e. over the BATCH     │       ║
//!   ║      └──────┬───────┘  dimension               │       ║
//!   ║             │  w [batch, batch]                │       ║
//!   ║      ┌──────▼───────┐          │               │       ║
//!   ║      │  w @ p       │◄─────────┘  matmul OUT   │       ║
//!   ║      └──────┬───────┘  [batch, embed]          │       ║
//!   ║      ┌──────▼───────┐                          │       ║
//!   ║      │ Linear e → w │  matmul                  │       ║
//!   ║      └──────┬───────┘                          │       ║
//!   ║            (+)◄──────────────────────────────-─┘       ║
//!   ║             │        JOIN — residual                   ║
//!   ╚═════════════▼══════════════════════════════════════════╝
//!                        │
//!               output [batch, width]
//! ```
//!
//! The `[batch, batch]` similarity matrix is the block's largest intermediate
//! and grows **quadratically with batch size**. That makes batch the strongest
//! lever both on cost and on how much of the runtime the softmax accounts for
//! — which is the knob to reach for when tuning this workload, not width.
//!
//! # Why the scores are scaled
//!
//! By `1/sqrt(embed)`, exactly as attention scales by `1/sqrt(dim)`, and it is
//! designed in rather than left for a smoke check to find. The dot product of
//! two `embed`-length vectors grows with `embed`, so unscaled logits grow with
//! embedding width and the softmax saturates — at which point half the graph is
//! numerically degenerate while still timing beautifully, which is precisely
//! the failure this folder's "a boundary the workload exists to pose must
//! actually be in the graph" invariant exists to catch. A saturated softmax is
//! still a reduction, so the fusion boundary survives; what does not survive is
//! the equivalence check's ability to mean anything, since every plan would be
//! comparing the same degenerate values.
//!
//! The residual is there for the same class of reason: without it a stack of
//! softmax-weighted averages contracts towards its own mean over depth, and a
//! deep stack would be measuring the fusion of numerically dead activations. It
//! also matches the idiom of `mlp/` and the other stacked families here.

use burn::nn::{Gelu, Linear, LinearConfig};
use burn::prelude::*;
use burn::tensor::activation::softmax;

/// How the head is shaped. Every field is an experiment variable.
#[derive(Debug, Clone)]
pub struct ContrastiveHeadShape {
    /// Samples compared against each other. **The similarity matrix is
    /// `[batch, batch]`, so this is the only quadratic dimension** — it is the
    /// strongest lever on cost, and the lever that moves how much of the
    /// runtime the softmax reduction accounts for.
    pub batch: usize,
    /// The trunk's working width, and the width the residual stream carries.
    pub width: usize,
    /// Projection width the similarity is computed in. Also what sets the
    /// score scale, `1/sqrt(embed)`.
    pub embed: usize,
    /// Stacked similarity blocks. Depth multiplies the number of reduction
    /// boundaries, which is what the plan space is made of here — and it is
    /// the field that answers wave 2's "does cut count grow with repetition"
    /// objection, so a cut-count screen across depths is the first thing worth
    /// running on this workload.
    pub depth: usize,
}

impl Default for ContrastiveHeadShape {
    fn default() -> Self {
        // Sized so one forward pass is large enough to resolve the ~4% effects
        // this project hunts. Band quality tracks workload size — per-sample
        // dispersion is roughly fixed while the measured quantity is not — so
        // a shape that runs too fast produces a confident null rather than a
        // null. The arithmetic, at these values:
        //
        //   per block, in multiply-accumulate x2:
        //     project in    2 * batch * width * embed   = 1.61 GFLOP
        //     p @ pᵀ        2 * batch * batch * embed   = 1.61 GFLOP
        //     w @ p         2 * batch * batch * embed   = 1.61 GFLOP
        //     project back  2 * batch * embed * width   = 1.61 GFLOP
        //                                          per block  6.44 GFLOP
        //     x depth 6                                       38.6 GFLOP
        //     trunk         2 * batch * width * width  =        2.1 GFLOP
        //                                          per pass   ~40.7 GFLOP
        //
        // Against attention's default shape, which measures ~8.6 ms per
        // forward pass at ~6.4 GFLOP, that projects to roughly 50 ms per pass
        // — the same order as the depthwise-separable stack, which is the
        // largest workload in this folder and bands at 0.31% on an idle
        // machine. The projection assumes this graph sustains attention's
        // effective throughput; it is matmul-heavier, so it may run faster
        // than that and want scaling up. **Take a pilot before trusting it**,
        // and scale `batch` first, since it is the quadratic term.
        //
        // Widths are aligned — divisible by 8, the vector width the folder's
        // width sweep identifies as the MLP's governing variable — rather than
        // straddling a power of two. That sensitivity is a sweep result, not a
        // default: shape is a parameter here, so an operator hunting the
        // alignment mechanism sets 1025 or 769 explicitly rather than
        // inheriting an unaligned default that would confound every other
        // measurement taken on this file. ("Parity" is the wrong word for the
        // mechanism and the folder has retired it: 1032 is even, not a power
        // of two, aligned, and behaves like 1024.)
        //
        // **This matters more here than it did for the other candidates, and
        // it bounds what a null result licenses.** Attention itself flips
        // fusion category on width — full fusion at 256, no fusion at 257,
        // 258 and 384, at 19-100x signal-to-noise — and no rule tested so far
        // predicts which. So a null on this workload could mean the mechanism
        // is attention-specific, or merely that this shape sits where fusion
        // does not pay. Screen fusion's own worth on the chosen shape first
        // (measure-fusion-worth.sh), and screen more than one shape before
        // reporting the negative, or the comparison against attention is
        // being made at one arbitrary point of a surface known to move.
        Self {
            batch: 1024,
            width: 1024,
            embed: 768,
            depth: 6,
        }
    }
}

impl ContrastiveHeadShape {
    pub fn describe(&self) -> String {
        format!(
            "[{}x{}] -> trunk -> (proj->{}, p@pᵀ [{}x{}], softmax dim1, @p, proj->{}, +res) x{}",
            self.batch, self.width, self.embed, self.batch, self.batch, self.width, self.depth
        )
    }

    /// Operations per forward pass at the level Burn's fusion engine sees
    /// them. Reported so the plan space's size is visible in the output rather
    /// than implied.
    pub fn op_count(&self) -> usize {
        // per similarity block, 12:
        //   project in      matmul + bias add            2
        //   p @ pᵀ          matmul (transpose is a view) 1
        //   scale           elementwise scalar multiply  1
        //   softmax         max, exp, sum, divide       ~4
        //   weights @ p     matmul                       1
        //   project back    matmul + bias add            2
        //   residual        add                          1
        //
        // plus the trunk: one Linear (matmul + bias) and a Gelu (~5 ops) = 7.
        self.depth * 12 + 7
    }

    /// Reject a shape that cannot be built, with the offending values named.
    ///
    /// Fail loudly, never clamp. A silently-corrected shape produces perfectly
    /// respectable timings for a network nobody chose, and nothing downstream
    /// ever reveals which one was measured.
    pub fn validate(&self) -> Result<(), String> {
        if self.batch == 0 || self.width == 0 || self.embed == 0 || self.depth == 0 {
            return Err(format!(
                "batch, width, embed and depth must all be non-zero \
                 (batch={}, width={}, embed={}, depth={})",
                self.batch, self.width, self.embed, self.depth
            ));
        }
        Ok(())
    }

    pub fn init(&self, device: &Device) -> ContrastiveHead {
        if let Err(why) = self.validate() {
            panic!("invalid contrastive head shape: {why}");
        }
        ContrastiveHead {
            trunk: LinearConfig::new(self.width, self.width).init(device),
            activation: Gelu::new(),
            blocks: (0..self.depth)
                .map(|_| SimilarityBlock {
                    project: LinearConfig::new(self.width, self.embed).init(device),
                    restore: LinearConfig::new(self.embed, self.width).init(device),
                })
                .collect(),
            // Attention's 1/sqrt(dim), applied to the similarity's own inner
            // dimension. See the module doc for why this is designed in rather
            // than discovered late.
            scale: 1.0 / (self.embed as f32).sqrt(),
        }
    }
}

/// One similarity block: project down, compare every sample against every
/// other, softmax over the batch, mix, project back, add.
pub struct SimilarityBlock {
    project: Linear,
    restore: Linear,
}

/// A thin encoder trunk feeding a stack of similarity blocks.
pub struct ContrastiveHead {
    trunk: Linear,
    activation: Gelu,
    blocks: Vec<SimilarityBlock>,
    scale: f32,
}

impl ContrastiveHead {
    /// # Shapes
    ///   - input  `[batch, width]`
    ///   - output `[batch, width]`
    pub fn forward(&self, x: Tensor<2>) -> Tensor<2> {
        // The trunk is one layer on purpose — see the module doc's answer to
        // wave 2's backbone objection. Widening it would make this workload
        // measure an encoder's fusion behaviour rather than the sandwich's.
        let mut y = self.activation.forward(self.trunk.forward(x));

        for block in &self.blocks {
            let residual = y.clone();

            // [batch, width] -> [batch, embed]
            let projected = block.project.forward(y);

            // Matmul IN. [batch, embed] @ [embed, batch] -> [batch, batch].
            // Scaled here rather than after the softmax: the scale exists to
            // stop the logits growing with `embed` BEFORE they are exponentiated.
            let scores = projected
                .clone()
                .matmul(projected.clone().swap_dims(0, 1))
                * self.scale;

            // The reduction, and the reason this workload exists. Over dim 1 of
            // a square matrix, which is the BATCH dimension — every sample's
            // weights are a distribution over the whole batch, so the reduction
            // spans samples rather than a sequence axis.
            let weights = softmax(scores, 1);

            // Matmul OUT. [batch, batch] @ [batch, embed] -> [batch, embed].
            let mixed = weights.matmul(projected);

            y = block.restore.forward(mixed) + residual;
        }

        y
    }
}
