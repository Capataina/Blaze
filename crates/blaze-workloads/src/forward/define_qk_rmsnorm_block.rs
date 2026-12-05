//! A QK-RMSNorm transformer block — five reduction sites per block, and a third
//! reduction species.
//!
//! # Which hypothesis ingredient this isolates
//!
//! **Reduction COUNT and a third reduction SPECIES, holding the matmul sandwich
//! fixed.**
//!
//! Attention is this project's one architecture where an intermediate partition
//! beat both endpoints, and it discovers 5-8 merge cut points where every other
//! architecture measured so far discovers 0, 1 or 2. That leaves the mechanism
//! behind the win underdetermined in a specific way: is the interior optimum a
//! property of *softmax*, of *any* hard reduction sandwiched between
//! matmul-adjacent fusable regions, or of *repetition* down a stack?
//!
//! This block attacks that by changing one thing about attention and holding
//! the rest still. The matmul sandwich is the same one attention already has —
//! `Q @ Kᵀ → softmax → @ V`, untouched. What changes is that four RMSNorm sites
//! are added around it, taking the block from one reduction to five, and those
//! four are a reduction shape neither of this project's existing reduction
//! workloads uses. So the direct question is whether **cut count keeps scaling
//! past attention's 5-8 once reduction density rises**, or saturates.
//!
//! Three distinct reduction species now exist in the repertoire, and the
//! distinction is not cosmetic — each presents the fusion engine with a
//! different amount of live state at the boundary:
//!
//! ```text
//!   softmax      max, exp, sum, divide          two passes over the row
//!   LayerNorm    mean, then variance of the     TWO chained reductions, the
//!                centred tensor                 second consuming the first's
//!                                               broadcast output
//!   RMSNorm      mean of squares only           ONE reduction — no mean-centring
//! ```
//!
//! **RMSNorm differs from LayerNorm precisely by having no mean-centring.** It
//! normalises by the root mean square directly, so there is one reduction per
//! site rather than two, and no dependency between them. That makes it the
//! cheapest of the three boundaries in live state while still being a genuine
//! reduce-then-broadcast: it cannot emit its first output until it has consumed
//! its last input. If cut count tracks the number of reduction *sites*, this
//! block should discover many; if it tracks the *weight* of each boundary, the
//! four cheap RMSNorm sites should add little over plain attention. Those two
//! predictions differ, which is what makes the workload worth running.
//!
//! # The mechanism
//!
//! Register pressure from an extended live range — the same resource-ceiling
//! family attention's result already lives in. Each operation absorbed into a
//! fused kernel extends the lifetime of its inputs, temporaries and partial
//! sums; past some point the live-value count exceeds what the register file
//! holds and values spill. A reduction is the sharpest instance because it
//! cannot emit anything until it has consumed everything, so fusing across one
//! forces the whole intermediate to stay live.
//!
//! This mechanism is independently confirmed on this hardware. Apple Tech Talk
//! 111373, quoted in the research packets, describes the GPU lowering
//! "occupancy to keep registers on chip", with "excessive eviction and data
//! thrashing" when that fails.
//!
//! # Lineage, and the caveat that bounds it
//!
//! The shape is not invented. It is the forward-pass analogue of a production
//! regression that a framework maintainer diagnosed, reproduced and fixed:
//! `pytorch/pytorch` issue **#179423** (opened 2026-04-05) and its fix PR
//! **#179494**, merged the next day.
//!
//! From the issue body:
//!
//! > "Inductor generates fewer but larger fused Triton kernels in 2.11: ... Key
//! > difference: 2.11 fuses `_fused_rms_norm_backward` into adjacent kernels.
//! > 2.9.1 keeps them separate. The larger fused kernels run slower."
//!
//! And the sharper root-cause version, from the fix PR:
//!
//! > "`FusedMixOrderReductions.sub_node_can_fuse()` absorbs additional nodes
//! > into mixed-order reduction kernels without checking the resulting load
//! > count. This creates Triton kernels with excessive `tl.load()` calls in the
//! > RSPLIT loop, causing register spills and a +6.3ms/step regression on
//! > H100."
//!
//! The reporter's own model, quoted: "a transformer, `dim=512`, 11 blocks, GQA
//! attention with QK-RMSNorm (RMSNorm applied to Q and K individually before
//! the attention matmul), squared-leaky-ReLU MLP, RMSNorm before both attention
//! and MLP sub-blocks (4 RMSNorm sites per block, plus a final one). Batch x seq
//! = 32x2048, bf16 autocast."
//!
//! **THE LOAD-BEARING CAVEAT: that regression is on the BACKWARD pass.** The
//! op named in the diagnosis is `_fused_rms_norm_backward`. Blaze is
//! forward-only — every number this project produces covers roughly a third of
//! a training step. So what is built here is a **forward-pass analogue of a
//! confirmed backward-pass result on the identical architecture**, and that is
//! the whole of the claim. The research packet grades it accordingly: **high
//! confidence on the mechanism and the shape**, both directly quoted from a
//! merged, maintainer-reviewed fix with a working minimal repro; **medium
//! confidence on whether the forward pass reproduces a comparable effect** —
//! recorded as an open question, never as an assumption.
//!
//! **Transferability, quoted from the packet: "mechanism transfers, exact
//! trigger threshold (RSPLIT/load-count) does not."** Triton's `RSPLIT` loop
//! and its `tl.load()` accounting are CUDA/Triton-codegen specific and do not
//! transfer literally. The register-spill-from-live-value-count mechanism
//! underneath is architecture-general. Treat the mechanism as portable and
//! every numeric threshold in that report as an NVIDIA number.
//!
//! # Two deliberate departures from the source model
//!
//! **GQA is dropped.** The source uses grouped-query attention; this block uses
//! plain attention over the full `dim`, exactly as this repository's existing
//! `attention/` family does. The reason is that the question here is reduction
//! sites and cut count, and GQA changes the matmul shapes without adding a
//! reduction — so including it would move two variables at once and make this
//! block incomparable with the `attention/` result it exists to be read
//! against. Comparability with the family next door is worth more than fidelity
//! to a model nobody here is training.
//!
//! **There is no plain-LayerNorm toggle.** Swapping the norm species changes
//! the operation graph, so one architecture name would cover two different
//! topologies and the classification table would stop meaning one thing per
//! row. The LayerNorm species is covered by a separate family.
//!
//! # Why the RMSNorm is hand-rolled
//!
//! Written out with tensor operations rather than called as `nn::RmsNorm`, and
//! the reason is worth stating precisely because the obvious reason is wrong.
//!
//! **It is not that a library call would hide the reduction.** That is
//! BatchNorm's failure mode: a normalisation carrying running statistics reads
//! them from a stored buffer in inference mode and applies a plain affine
//! scale, so the reduction never enters the graph at all — which is exactly why
//! `group_norm/` hand-rolls its statistics. RMSNorm has no running statistics
//! by definition, and Burn's own implementation reflects that. At the pinned
//! revision `crates/burn-nn/src/modules/norm/rms.rs:74` reads:
//!
//! ```text
//!   let rms = (x.clone().cast(DType::F32).square().mean_dim(D - 1)
//!              + self.epsilon).sqrt();
//! ```
//!
//! The reduction is computed live on every forward pass. So the library call
//! would pose the boundary honestly.
//!
//! What it would *also* do is wrap that reduction in a `cast(DType::F32)` and a
//! `cast(dtype)` back — a dtype-policy round trip that is not part of the shape
//! under test. At four norm sites per block that is eight extra casts per block
//! sitting directly on the boundaries being measured, changing what the fusion
//! engine sees for reasons that have nothing to do with the hypothesis. Writing
//! the sequence out fixes exactly the operations this workload means to pose,
//! and keeps it fixed if the library's dtype policy changes.
//!
//! The general form of the rule this follows is the folder's: a boundary the
//! workload exists to pose must actually be in the graph, and the only way to
//! know what is in the graph is to check which operations it contains.
//!
//! # The graph
//!
//! ```text
//!               input [batch, seq, dim]
//!                      │
//!    ╔═════════════════▼════════════════════════════════════╗
//!    ║  block                                     × depth   ║
//!    ║                                                      ║
//!    ║    x ──┬───────────────────────────────────────┐     ║
//!    ║        ▼                                       │     ║
//!    ║     RMSNorm            REDUCTION 1             │     ║
//!    ║        ├──────────┬──────────┐                 │     ║
//!    ║        ▼          ▼          ▼                 │     ║
//!    ║      Q proj    K proj     V proj   3 matmuls   │     ║
//!    ║        ▼          ▼          │                 │     ║
//!    ║     RMSNorm    RMSNorm       │     REDUCTIONS  │     ║
//!    ║        │          │          │     2 and 3, on │     ║
//!    ║        │          │          │     Q and K     │     ║
//!    ║        │          │          │     INDIVIDUALLY│     ║
//!    ║        └────┬─────┘          │                 │     ║
//!    ║             ▼                │                 │     ║
//!    ║          Q @ Kᵀ              │     matmul      │     ║
//!    ║             ▼                │     [b,seq,seq] │     ║
//!    ║           × scale            │     elementwise │     ║
//!    ║             ▼                │                 │     ║
//!    ║          softmax             │     REDUCTION 4 │     ║
//!    ║             └───────┬────────┘                 │     ║
//!    ║                     ▼                          │     ║
//!    ║                 attn @ V           matmul      │     ║
//!    ║                     ▼                          │     ║
//!    ║                 out proj           matmul      │     ║
//!    ║                     ▼                          │     ║
//!    ║                    (+)◄─────────────────────── ┘     ║
//!    ║                     │              JOIN              ║
//!    ║                     ├──────────────────────────┐     ║
//!    ║                     ▼                          │     ║
//!    ║                  RMSNorm           REDUCTION 5 │     ║
//!    ║                     ▼                          │     ║
//!    ║              Linear dim → dim*expansion        │     ║
//!    ║                     ▼                          │     ║
//!    ║              squared-leaky-ReLU    a = lrelu(x)│     ║
//!    ║                     ▼              then a*a    │     ║
//!    ║              Linear dim*expansion → dim        │     ║
//!    ║                     ▼                          │     ║
//!    ║                    (+)◄─────────────────────── ┘     ║
//!    ║                     │              JOIN              ║
//!    ╚═════════════════════▼════════════════════════════════╝
//!                          │
//!                          ▼
//!               output [batch, seq, dim]
//! ```
//!
//! Five reduction sites per block, four of them RMSNorm and one softmax, with
//! two residual joins constraining how the graph either side of them may be
//! cut. The `[batch, seq, seq]` attention matrix remains the largest
//! intermediate and still grows quadratically with sequence length.

use burn::nn::{Linear, LinearConfig};
use burn::prelude::*;
use burn::tensor::Distribution;
use burn::tensor::activation::{leaky_relu, softmax};

/// The negative slope of the leaky ReLU inside the squared activation.
///
/// A file constant rather than a shape field, deliberately. The shape struct
/// holds the experiment's independent variables — the things that change the
/// operation graph or its extents — and this changes neither: any non-zero
/// slope emits the same operations on the same tensors. It is fixed at the
/// small conventional value the source model's "squared-leaky-ReLU" implies.
const NEGATIVE_SLOPE: f64 = 0.01;

/// How the stack is shaped. Every field is an experiment variable.
#[derive(Debug, Clone)]
pub struct QkRmsNormBlockShape {
    pub batch: usize,
    pub seq: usize,
    /// Model width. Also the width of every projection, since GQA is dropped
    /// and there is no head split.
    pub dim: usize,
    /// Feed-forward expansion ratio — the hidden width is `dim * expansion`.
    pub expansion: usize,
    /// Stacked blocks. Depth multiplies the number of reduction boundaries,
    /// which is the quantity this workload exists to vary.
    pub depth: usize,
    /// Added inside the square root for numerical stability.
    pub epsilon: f32,
}

impl Default for QkRmsNormBlockShape {
    fn default() -> Self {
        // Anchored on the attention family's default (batch 8, seq 256, dim
        // 256, depth 4), because this block is strictly heavier than that one
        // and the two are meant to be read against each other.
        //
        // TWO sizing decisions, both worth stating because both are load
        // bearing and neither is obvious.
        //
        // DEPTH 8 rather than attention's 4. Band quality tracks workload size
        // — per-sample dispersion is roughly fixed while the measured quantity
        // is not — so a workload under ~50 ms cannot resolve the 4% effects
        // this project hunts. Depth is the right lever to reach that rather
        // than sequence length, because depth multiplies reduction sites and
        // reduction count IS the hypothesis, while raising seq would enlarge
        // the [b,seq,seq] matrix and shift the balance toward the softmax —
        // moving a second variable in the exact place the comparison lives.
        // At depth 8 the block presents 40 reduction sites per forward pass.
        //
        // DIM 256 rather than a larger width, and this is not a free choice.
        // The width sweep recorded in ../../CLAUDE.md found the attention
        // family pays for fusion ONLY at width 256: at 257, 258 and 384 the
        // unfused endpoint wins outright, by 8% to 29% at 19-100x the noise
        // band. This block contains an attention sub-block, so any other width
        // risks dragging the whole workload to a settled "no fusion" verdict
        // that would mask the interior question entirely. 256 is the width at
        // which a fusion decision is still on the table.
        //
        // The per-pass cost is an ESTIMATE, not a measurement: roughly 2.5-3x
        // attention's per-block cost at equal shape, doubled by depth, putting
        // one forward pass somewhere near 45-55 ms. That is within a factor of
        // about 1.5 either way and should be re-sized after a pilot run rather
        // than trusted.
        Self {
            batch: 8,
            seq: 256,
            dim: 256,
            expansion: 4,
            depth: 8,
            epsilon: 1e-5,
        }
    }
}

impl QkRmsNormBlockShape {
    /// Reduction sites per forward pass — four RMSNorm and one softmax per
    /// block. Reported because reduction density is the independent variable
    /// this workload exists to raise, so it should be visible in the output
    /// rather than inferred from the depth.
    pub fn reduction_sites(&self) -> usize {
        self.depth * 5
    }

    pub fn describe(&self) -> String {
        format!(
            "[{}x{}x{}] -> (rmsnorm -> QKV -> rmsnorm(Q),rmsnorm(K) -> softmax -> @V -> proj + res -> rmsnorm -> ff[x{}] + res) x{} [{} reduction sites]",
            self.batch,
            self.seq,
            self.dim,
            self.expansion,
            self.depth,
            self.reduction_sites()
        )
    }

    /// Operations per forward pass, counted at the level Burn's fusion engine
    /// sees them. Spelled out rather than asserted, so a reader can check the
    /// arithmetic against the graph above instead of trusting the total.
    ///
    /// ```text
    ///   4 x RMSNorm      6 each   square, mean_dim, add eps,     = 24
    ///                             sqrt, divide, scale by gamma
    ///   Q, K, V proj     6        3 matmuls + 3 bias adds
    ///   Q @ Kᵀ           2        swap_dims + matmul
    ///   x scale          1        elementwise
    ///   softmax          4        max, exp, sum, divide
    ///   attn @ V         1        matmul
    ///   out proj         2        matmul + bias add
    ///   residual adds    2        one per sub-block
    ///   feed-forward     7        matmul + bias, leaky_relu (~2),
    ///                             square, matmul + bias
    ///                             ----
    ///                             49 per block
    /// ```
    pub fn op_count(&self) -> usize {
        self.depth * 49
    }

    /// Reject a shape that cannot be built, naming what was wrong.
    ///
    /// Every field here must be non-zero: a zero dim or expansion asks for a
    /// matmul with no inner dimension, a zero depth asks for a stack with no
    /// blocks, and a zero batch or seq asks for an empty tensor. The offenders
    /// are collected rather than reported one at a time, so a caller fixing a
    /// generated configuration sees all of them in one pass instead of
    /// discovering the second after fixing the first.
    ///
    /// Fail loudly, never clamp: a silently corrected shape produces perfectly
    /// respectable timings for a network nobody asked for, and nothing
    /// downstream would ever reveal which one had been measured.
    pub fn validate(&self) -> Result<(), String> {
        let mut offenders = Vec::new();
        if self.batch == 0 {
            offenders.push("batch");
        }
        if self.seq == 0 {
            offenders.push("seq");
        }
        if self.dim == 0 {
            offenders.push("dim");
        }
        if self.expansion == 0 {
            offenders.push("expansion");
        }
        if self.depth == 0 {
            offenders.push("depth");
        }
        if !offenders.is_empty() {
            return Err(format!(
                "these must be non-zero: {} (batch={}, seq={}, dim={}, expansion={}, depth={})",
                offenders.join(", "),
                self.batch,
                self.seq,
                self.dim,
                self.expansion,
                self.depth
            ));
        }
        Ok(())
    }

    pub fn init(&self, device: &Device) -> QkRmsNormStack {
        if let Err(why) = self.validate() {
            panic!("invalid qk-rmsnorm block shape: {why}");
        }
        let hidden = self.dim * self.expansion;
        QkRmsNormStack {
            blocks: (0..self.depth)
                .map(|_| QkRmsNormBlock {
                    query: LinearConfig::new(self.dim, self.dim).init(device),
                    key: LinearConfig::new(self.dim, self.dim).init(device),
                    value: LinearConfig::new(self.dim, self.dim).init(device),
                    output: LinearConfig::new(self.dim, self.dim).init(device),
                    up: LinearConfig::new(self.dim, hidden).init(device),
                    down: LinearConfig::new(hidden, self.dim).init(device),
                    // Plain tensors rather than registered parameters: this
                    // project runs forward-only with no autodiff, and the
                    // group-norm tower already establishes the idiom. Shape is
                    // what matters — [1, 1, dim] broadcasts across batch and
                    // sequence. The VALUES are arbitrary, because accuracy is
                    // irrelevant here except as a control variable and a gain
                    // vector cannot change the operation graph.
                    attention_gamma: gamma(self.dim, device),
                    query_gamma: gamma(self.dim, device),
                    key_gamma: gamma(self.dim, device),
                    feedforward_gamma: gamma(self.dim, device),
                })
                .collect(),
            scale: 1.0 / (self.dim as f32).sqrt(),
            epsilon: self.epsilon,
        }
    }
}

fn gamma(dim: usize, device: &Device) -> Tensor<3> {
    Tensor::<3>::random([1, 1, dim], Distribution::Default, device)
}

/// Root-mean-square normalisation: `x * rsqrt(mean(x²) + eps) * gamma`.
///
/// Written as a divide by the square root rather than a multiply by a
/// reciprocal square root, matching both the group-norm tower next door and
/// Burn's own `nn::RmsNorm`, so the three emit the same boundary shape.
///
/// The mean of squares is the reduction, and it is the entire reason this
/// workload exists. Note that `square()` is used rather than `powf_scalar(2.0)`
/// — the group-norm tower reaches for the latter, but a general power lowers to
/// a transcendental (exp/log) while a square is a multiply, and this block puts
/// four of them per block directly on the boundaries being measured. `square()`
/// is also the operation Burn's own RmsNorm emits, which keeps this sequence
/// comparable with the library's.
///
/// There is ONE reduction here, not two. That is what separates RMSNorm from
/// LayerNorm, which must first reduce to a mean, broadcast it back to centre
/// the tensor, then reduce again over the centred result.
fn rms_norm(x: Tensor<3>, gamma: &Tensor<3>, epsilon: f32) -> Tensor<3> {
    // REDUCTION over the last axis: [batch, seq, dim] -> [batch, seq, 1].
    // Nothing downstream can emit its first output until this has consumed its
    // last input, which is what makes it the hard fusion boundary.
    let mean_square = x.clone().square().mean_dim(2);
    let rms = mean_square.add_scalar(epsilon).sqrt();
    // BROADCAST back over every element the reduction consumed.
    x / rms * gamma.clone()
}

pub struct QkRmsNormBlock {
    query: Linear,
    key: Linear,
    value: Linear,
    output: Linear,
    up: Linear,
    down: Linear,
    attention_gamma: Tensor<3>,
    query_gamma: Tensor<3>,
    key_gamma: Tensor<3>,
    feedforward_gamma: Tensor<3>,
}

pub struct QkRmsNormStack {
    blocks: Vec<QkRmsNormBlock>,
    scale: f32,
    epsilon: f32,
}

impl QkRmsNormStack {
    /// # Shapes
    ///   - input  `[batch, seq, dim]`
    ///   - output `[batch, seq, dim]`
    pub fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let mut y = x;
        for block in &self.blocks {
            // ---- attention sub-block ----
            let residual = y.clone();

            // REDUCTION 1, before the projections.
            let normed = rms_norm(y, &block.attention_gamma, self.epsilon);

            // REDUCTIONS 2 and 3: RMSNorm applied to Q and K INDIVIDUALLY,
            // after their projections and before the attention matmul. This is
            // the "QK-RMSNorm" the source model is named for, and the pair of
            // sites that distinguishes this block from a plain pre-norm
            // transformer.
            let q = rms_norm(
                block.query.forward(normed.clone()),
                &block.query_gamma,
                self.epsilon,
            );
            let k = rms_norm(
                block.key.forward(normed.clone()),
                &block.key_gamma,
                self.epsilon,
            );
            let v = block.value.forward(normed);

            // [batch, seq, dim] @ [batch, dim, seq] -> [batch, seq, seq]
            let scores = q.matmul(k.swap_dims(1, 2)) * self.scale;
            // REDUCTION 4 — the boundary attention's own result turns on.
            let weights = softmax(scores, 2);
            let attended = weights.matmul(v);

            let y_attention = block.output.forward(attended) + residual;

            // ---- feed-forward sub-block ----
            let residual = y_attention.clone();

            // REDUCTION 5, before the feed-forward.
            let normed = rms_norm(y_attention, &block.feedforward_gamma, self.epsilon);
            let hidden = block.up.forward(normed);

            // Squared leaky ReLU, the source model's stated activation: take
            // the leaky ReLU, then square it. Squaring after a leaky ReLU makes
            // the negative branch positive-but-small rather than discarding it,
            // which is the point of the activation and the reason it is not
            // interchangeable with a plain squared ReLU.
            let activated = leaky_relu(hidden, NEGATIVE_SLOPE).square();

            y = block.down.forward(activated) + residual;
        }
        y
    }
}
