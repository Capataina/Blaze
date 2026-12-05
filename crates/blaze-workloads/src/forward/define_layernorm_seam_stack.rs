//! An isolated LayerNorm seam stack — the mean/variance/normalise
//! decomposition repeated N times, with no matmul anywhere in the graph.
//!
//! # The one ingredient this isolates: the reduction species, with the matmul removed
//!
//! Blaze's headline result is an interior optimum on attention, where a
//! softmax reduction sits between two matmuls. Three ingredients are entangled
//! in that result and the win could belong to any of them:
//!
//! ```text
//!   (a) the softmax species specifically
//!   (b) any hard reduction sandwiched between fusable regions
//!   (c) the repetition down a stack
//! ```
//!
//! This workload removes the matmul and keeps the reduction. Nothing here is
//! compute-bound, nothing here is served by a tuned vendor GEMM, and the only
//! structural feature in the graph is the reduce-then-broadcast seam, repeated.
//! It is to `attention/` what `elementwise/` is to `mlp/`: the same question
//! with the matmul taken out, so that whatever survives is a property of the
//! boundary rather than of the arithmetic around it.
//!
//! # The mechanism, and why a norm seam is the hardest legal cut
//!
//! A reduction cannot emit its first output until it has consumed its last
//! input. Fusing across one therefore forces the whole `[batch, width]`
//! activation to stay live while the `[batch, 1]` statistic is produced, and
//! then live again while it is broadcast back. Two reductions per seam make
//! that worse rather than twice: the second reduction consumes the *broadcast
//! output of the first*, so a greedily-fused seam keeps the centred tensor
//! alive across a second full pass over it.
//!
//! That is the register-pressure mechanism the elementwise chain tests without
//! a reduction, and the reduce-then-broadcast mechanism the GroupNorm tower
//! tests with a convolution wrapped around it. This file is the version with
//! neither wrapper.
//!
//! # THE SUB-PREDICTION TO CHECK BEFORE READING ANY TIMING
//!
//! `research/Fusion Policy Candidates, Wave 5 — Production Compiler Source.md`
//! establishes, from TVM's own source, that a mature production compiler never
//! classifies the norm ops at all. `src/relay/op/nn/nn.cc` registers
//! `nn.layer_norm`, `nn.batch_norm` and `nn.group_norm` with no
//! `.set_attr<TOpPattern>` call anywhere in the registration, and
//! `src/relay/transforms/fuse_ops.cc:183-189` comments "If the pattern is not
//! annotated we will default to opaque" and then sets `OpPatternKind
//! op_pattern = kOpaque`. So in TVM a LayerNorm is one indivisible unit and
//! the partition search is offered **zero** internal decision points at it,
//! by omission rather than by policy.
//!
//! The packet's prediction for Burn is therefore near-zero cuts **localised at
//! the mean/variance/normalise seams specifically**, and the thing to count is
//! not the total cut count but *where* the cuts land. Run
//! `BLAZE_LOG_MERGES=1` on this workload before timing anything:
//!
//! ```text
//!   cuts AT the seams        the boundary is real, matmul-sandwiching is NOT
//!                            required to create the decision point, and this
//!                            workload can be measured on the merge axis
//!
//!   cuts elsewhere ONLY      Burn shares TVM's opaque treatment of the seam.
//!                            That is itself the answer, and it routes this
//!                            candidate to the ops-per-kernel axis, where SE
//!                            and GroupNorm had to go for the same reason
//!
//!   no cuts at all           the whole stack fused into one block; merge axis
//!                            inert, exactly as on the CNN
//! ```
//!
//! **The packet flags its own weak link and this file inherits it:** CubeCL's
//! fuser was never read, and may not share TVM's op-classification design at
//! all. TVM's convention is a reason to *look*, not a prediction to trust.
//!
//! # Lineage — and the contradiction this workload exists to resolve
//!
//! The literature on this exact op family points the opposite way to Blaze's
//! own softmax result, which is why the controlled test is worth building.
//!
//! **Apollo (MLSys '22), Table 3, BERT sub-graphs — high confidence, primary
//! source read as a PDF.** MindSpore with no special fusion runs Fig.5(a) at
//! 527 µs; disabling Apollo's Layer II drops it to 224 µs; Apollo with
//! everything enabled drops it further to 98 µs, and the same pattern holds
//! for 5(b) and 5(c). **That is monotonic toward FULL fusion, not an interior
//! optimum** — and it is the direct contradiction of what Blaze's own softmax
//! seam resolved to. Note the middle number precisely: 224 µs is Apollo with
//! one of its own layers ablated, not a partial *partition* of the graph.
//!
//! **Apollo's worked mechanism example is LogSoftMax, NOT LayerNorm.** It must
//! not be presented as a LayerNorm mechanism. Its reasoning, quoted: "The
//! tiled subtraction must wait for the completion of all simultaneously
//! executed tiles of the reduction, preventing the fusion between the two
//! tiled operations... As such, LogSoftMax is not a fusible candidate."
//!
//! **FusionStitching (arXiv:2009.10924) §7.4 — LOWER CONFIDENCE, flagged.** On
//! a BERT/Transformer LayerNorm pattern, XLA produces 4 kernels and
//! FusionStitching finds one merged kernel at "1.23x speedup comparing with
//! the sum of all 4 kernels with XLA". The packet obtained this at summary
//! level and never re-verified it to character precision; treat the figure as
//! indicative.
//!
//! **The caveat that binds both, and it is the reason neither settles
//! anything.** Neither Apollo nor FusionStitching ever tested an intermediate
//! partition. Both compare a vendor default against their own best plan, which
//! is a two-point comparison, not a sweep of the partition lattice. So "the
//! literature says LayerNorm favours full fusion" is fully compatible with an
//! interior optimum existing and simply never having been measured. Only an
//! exhaustive sweep on Burn's own fuser resolves it, and that is what this file
//! is for.
//!
//! `networks/CLAUDE.md` owns one further constraint on what may be cited about
//! fused LayerNorm performance, and it is a *verified-absent* claim about this
//! folder rather than a citation — so it is not restated here, where restating
//! it would be the thing it forbids.
//!
//! # Why the statistics are hand-rolled and `nn::LayerNorm` is not used
//!
//! This is the load-bearing construction decision, and it is the same trap
//! `group_norm/` recorded — one library call away, and it would not have failed
//! visibly.
//!
//! A normalisation layer in **inference mode does not reduce at all**. It reads
//! statistics out of a stored buffer and applies them as a plain affine scale.
//! A stack built on `nn::LayerNorm` would therefore present the fusion engine
//! with an unbroken elementwise chain, pose **none** of the reduce-then-
//! broadcast question this workload exists to ask, and still return a tight,
//! plausible, entirely meaningless set of timings. On a workload whose whole
//! purpose is counting cuts at the seam, a graph with no seam in it is the
//! worst possible failure: it answers confidently and wrongly.
//!
//! So every statistic is computed from the activations on every forward pass,
//! with tensor operations, in the graph. Each one below is an operation the
//! fusion engine can see and must make a decision about.
//!
//! # The graph
//!
//! ```text
//!               input [batch, width]
//!                      │
//!    ╔═════════════════▼══════════════════════════════╗
//!    ║  seam                               × depth    ║
//!    ║                                                ║
//!    ║       y ───────────────┐                       ║
//!    ║       │                │                       ║
//!    ║ ┌─────▼──────┐         │                       ║
//!    ║ │  mean over │ REDUCE  │  (every element is    ║
//!    ║ │ the feature│ [b, 1]  │   needed before the   ║
//!    ║ │    axis    │         │   first output exists)║
//!    ║ └─────┬──────┘         │                       ║
//!    ║      (−)◄──────────────┘  BROADCAST            ║
//!    ║       │                                        ║
//!    ║    centred ──┬─────────────────┐               ║
//!    ║       │      │           ┌─────▼──────┐        ║
//!    ║       │      │           │   square   │        ║
//!    ║       │      │           └─────┬──────┘        ║
//!    ║       │      │           ┌─────▼──────┐        ║
//!    ║       │      │           │  mean of   │ REDUCE ║
//!    ║       │      │           │  squares   │ [b, 1] ║
//!    ║       │      │           └─────┬──────┘        ║
//!    ║       │      │           ┌─────▼──────┐        ║
//!    ║       │      │           │ sqrt(v+eps)│        ║
//!    ║       │      │           └─────┬──────┘        ║
//!    ║      (÷)◄────┴─────────────────┘  BROADCAST    ║
//!    ║       │                                        ║
//!    ║ ┌─────▼──────┐                                 ║
//!    ║ │  × γ  + β  │  per-feature [1, width],        ║
//!    ║ └─────┬──────┘  BROADCAST over batch           ║
//!    ╚═══════▼════════════════════════════════════════╝
//!                      │
//!                      ▼
//!              output [batch, width]
//!
//!   no matmul, no convolution, no activation — nothing in this graph
//!   except the seam and the affine that follows it
//! ```
//!
//! # Why nothing sits between the seams, and why γ/β are real parameters
//!
//! The seams are stacked bare, with no activation between them, because an
//! activation would be a second structural feature and this workload's whole
//! claim is that it has exactly one. Inserting a `tanh` was the alternative and
//! it was declined for that reason: it would make the file a second elementwise
//! chain with reductions bolted on, and `elementwise/` already owns that
//! question.
//!
//! The cost of stacking bare is that normalisation is close to **idempotent** —
//! a normalised tensor re-normalises to itself, so without parameters every
//! seam past the first would consume statistics it already knows the answer to,
//! the graph would be degenerate, and the `smoke` branch would be reading back
//! values that prove nothing about whether the stack works. The per-seam affine
//! is what prevents that: γ near 1 and β near 0 with a small random
//! perturbation, **different per seam**, so each seam receives a genuinely
//! different distribution from the one before it and the statistics it computes
//! are genuinely different numbers.
//!
//! The perturbation is deliberately small (±1%). Large γ would let the stack
//! drift toward saturation over 48 seams and turn a fusion measurement into a
//! numerics experiment; the seams re-normalise, so the drift is bounded either
//! way, but ±1% makes that argument unnecessary rather than merely winnable.

use burn::prelude::*;
use burn::tensor::Distribution;

/// How the stack is shaped. Every field is an experiment variable.
#[derive(Debug, Clone)]
pub struct LayerNormSeamShape {
    pub batch: usize,
    /// The feature axis, and therefore the **length of every reduction** in the
    /// graph. This is the knob that moves the shape of the reduction without
    /// changing how many of them there are.
    pub width: usize,
    /// Number of seams. Each seam is one full mean/variance/normalise/affine
    /// decomposition, so this directly sets how many reduce-then-broadcast
    /// boundaries a maximally-fusing planner will try to pack into one kernel.
    pub depth: usize,
    /// Added inside the square root for numerical stability.
    pub epsilon: f32,
}

impl Default for LayerNormSeamShape {
    fn default() -> Self {
        // SIZED FOR THE BAND, NOT FOR SPEED. Per-sample dispersion is roughly
        // fixed while the measured quantity is not, so a workload under ~50 ms
        // cannot resolve the ~4% effects this project hunts — the GroupNorm
        // tower measured +/-3.04% at 15.8 ms and +/-0.84% at 166.6 ms, the same
        // network on the same machine. Sizing up is a correctness requirement.
        //
        // The arithmetic, stated so a pilot can correct it rather than replace
        // it. One activation tensor is 4 * batch * width bytes = 67.1 MB at
        // 4096 x 4096. This graph is entirely memory-bound, so runtime is
        // traffic over bandwidth:
        //
        //   FUSED, ~4 full-tensor passes per seam (the reduction must re-read
        //   what it reduced, and the normalise pass re-reads it again):
        //       48 seams * 4 passes * 67.1 MB  ~=  12.9 GB
        //
        //   UNFUSED, ~15 full-tensor passes per seam (every one of the nine
        //   operations round-trips its operands through memory):
        //       48 seams * 15 passes * 67.1 MB ~= 48.3 GB
        //
        // The FUSED arm is what has to clear ~50 ms, because it is the faster
        // of the two and therefore sets the resolution. Against a bandwidth
        // figure that is an ASSUMPTION about the M5 rather than a measurement,
        // that means erring high:
        //
        //       ~150 GB/s  (M4-base class)  ->  ~86 ms fused, ~322 ms unfused
        //       ~273 GB/s  (M4-Pro class)   ->  ~47 ms fused, ~177 ms unfused
        //
        // So the default clears the bar comfortably on the slower assumption
        // and still lands at the bar on the faster one. Overshooting costs a
        // pilot run; undershooting costs a whole measurement that cannot decide
        // anything, which is the asymmetry that sets this default. `batch` is
        // the field to move either way — it scales traffic linearly without
        // touching the reduction length or the op count.
        //
        // Width 4096 is chosen rather than derived. It is the realistic
        // LayerNorm feature width in a transformer, and it is divisible by 8 —
        // the shape-sensitivity question belongs to `mlp/` and `attention/`,
        // which own the width sweep, and dragging alignment into this file
        // would entangle a second variable with the one it exists to isolate.
        // Sweep the neighbours later, as a deliberate probe, not as a default.
        //
        // Depth 48 matches the elementwise chain's depth so the two are
        // comparable without rescaling, and gives 432 operations — the same
        // order as the residual MLP's ~580, which Burn's fusion search is known
        // to handle at a tolerable exploration cost.
        Self {
            batch: 4096,
            width: 4096,
            depth: 48,
            epsilon: 1e-5,
        }
    }
}

impl LayerNormSeamShape {
    pub fn describe(&self) -> String {
        format!(
            "[{}x{}] -> (mean, centre, var, sqrt, normalise, scale, shift) x{} -> [{}x{}]",
            self.batch, self.width, self.depth, self.batch, self.width
        )
    }

    /// Operations per forward pass at the level Burn's fusion engine sees them.
    ///
    /// Reported so the size of the fusable region is visible in the output
    /// rather than implied — a reader should not have to trust that "deeper"
    /// actually produced more to fuse.
    pub fn op_count(&self) -> usize {
        // per seam, nine operations, two of which are reductions:
        //   1  mean over the feature axis          REDUCE   -> [batch, 1]
        //   2  subtract the mean                   BROADCAST
        //   3  square the centred tensor
        //   4  mean of the squares                 REDUCE   -> [batch, 1]
        //   5  add epsilon
        //   6  square root
        //   7  divide the centred tensor by it     BROADCAST
        //   8  multiply by gamma                   BROADCAST over batch
        //   9  add beta                            BROADCAST over batch
        self.depth * 9
    }

    /// Reject a shape that cannot be built, with the offending numbers in the
    /// message.
    ///
    /// Fail loudly rather than clamp: a silent clamp produces perfectly
    /// respectable timings for a network nobody asked for, and nothing
    /// downstream ever reveals which one was measured.
    pub fn validate(&self) -> Result<(), String> {
        if self.batch == 0 || self.width == 0 || self.depth == 0 {
            return Err(format!(
                "batch, width and depth must all be non-zero (batch={}, width={}, depth={})",
                self.batch, self.width, self.depth
            ));
        }
        // A reduction over one element has zero variance by construction, so
        // the whole seam collapses to `0 / sqrt(eps)` and the workload measures
        // a graph with no statistics in it — the degenerate case this file's
        // entire construction exists to avoid, arrived at by a shape rather
        // than by a library call.
        if self.width < 2 {
            return Err(format!(
                "width must be at least 2 for the variance reduction to be meaningful (width={})",
                self.width
            ));
        }
        // A non-positive epsilon lets `sqrt(var + eps)` reach zero on a
        // constant row, and the division then produces inf or NaN. The `smoke`
        // branch would catch it, but it would catch it as a broken network
        // rather than as an impossible shape, which is the wrong diagnosis to
        // hand someone.
        if self.epsilon <= 0.0 || self.epsilon.is_nan() {
            return Err(format!(
                "epsilon must be positive to keep the normalise divisor away from zero (epsilon={})",
                self.epsilon
            ));
        }
        Ok(())
    }

    pub fn init(&self, device: &Device) -> LayerNormSeamStack {
        if let Err(why) = self.validate() {
            panic!("invalid layernorm seam shape: {why}");
        }

        // gamma near 1, beta near 0, both perturbed by +/-1% and both DIFFERENT
        // PER SEAM — see the file header for why the perturbation exists and
        // why it is small.
        //
        // Built from `Distribution::Default` plus scalar arithmetic rather than
        // a parameterised distribution: `Default` is the variant every other
        // network in this folder already uses, so this construction adds no
        // API surface that could differ between the two Burn checkouts the
        // workload is compiled against. On the CubeCL float path — the backend
        // that actually runs here — `Default` is uniform [0, 1), verified at
        // `burn-cubecl/src/ops/tensor.rs:45`, which is what makes the intervals
        // below exact rather than approximate.
        let seams = (0..self.depth)
            .map(|_| LayerNormSeam {
                // Uniform in [0, 1) -> [0.99, 1.01)
                gamma: Tensor::<2>::random([1, self.width], Distribution::Default, device)
                    .mul_scalar(0.02)
                    .add_scalar(0.99),
                // Uniform in [0, 1) -> [-0.01, 0.01)
                beta: Tensor::<2>::random([1, self.width], Distribution::Default, device)
                    .mul_scalar(0.02)
                    .add_scalar(-0.01),
            })
            .collect();

        LayerNormSeamStack {
            seams,
            epsilon: self.epsilon,
        }
    }
}

/// One seam's learned parameters.
///
/// Plain tensors rather than registered parameters, matching `group_norm/` and
/// `elementwise/`: this project runs forward-only with no autodiff, and the
/// shape is what matters — `[1, width]` broadcasts across the batch.
pub struct LayerNormSeam {
    gamma: Tensor<2>,
    beta: Tensor<2>,
}

/// A stack of bare LayerNorm seams. No matmuls, no convolutions, no
/// activations — the reduction and its affine, repeated.
pub struct LayerNormSeamStack {
    seams: Vec<LayerNormSeam>,
    epsilon: f32,
}

impl LayerNormSeamStack {
    /// # Shapes
    ///   - input  `[batch, width]`
    ///   - output `[batch, width]`
    pub fn forward(&self, x: Tensor<2>) -> Tensor<2> {
        let mut y = x;
        for seam in &self.seams {
            // First reduction, then broadcast back to centre the row.
            let mean = y.clone().mean_dim(1);
            let centred = y - mean;

            // Second reduction, consuming the first's broadcast output. Written
            // as the mean of the squared deviations rather than as a library
            // `var` call, deliberately: the point of this workload is that the
            // fusion engine sees reduce -> broadcast -> reduce -> broadcast as
            // separate operations it must decide how to cut. A single fused
            // library call would hide exactly the boundary being measured.
            let variance = centred.clone().powf_scalar(2.0).mean_dim(1);
            let normalised = centred / variance.add_scalar(self.epsilon).sqrt();

            y = normalised * seam.gamma.clone() + seam.beta.clone();
        }
        y
    }
}
