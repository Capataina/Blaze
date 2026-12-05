//! An aligned-width LayerNorm → GELU stack: **a falsification test aimed at one
//! of this project's own claims**, not a candidate hunting a win.
//!
//! Every other family in this folder was built to *find* something. This one was
//! built to try to *break* something Blaze already believes, before that belief
//! ships in a paper. A null result here is the good outcome, and a positive
//! result is a correction the write-up needs more than it needs another win.
//!
//! # The claim under threat
//!
//! Blaze's most novel-looking result is that the same residual feed-forward
//! stack wants **full fusion at width 1024** and loses to it at **width 1025**:
//!
//! ```text
//!   mlp @ 1024   +5.83%  fusion worth   band 1.05%   SNR  5.6×   FULL FUSION
//!   mlp @ 1025  −16.94%  fusion worth   band 1.21%   SNR 14.1×   NO FUSION
//! ```
//!
//! One unit apart, opposite fusion verdicts, reproduced three times, both sides
//! clean and settled. (Those two rows are the classification table's, taken
//! through the full plan search; the later forced-plan width screen puts the
//! same two shapes at +6.67% and −15.51%. Different instrument, same story —
//! `../../../CLAUDE.md` owns both tables and the distinction between them.)
//!
//! The claim built on that is the **width-alignment claim**: fusion-plan
//! optimality flips on the alignment of the matmul's inner dimension — its
//! divisibility by the vector width.
//!
//! **A note on the wording, because the earlier form is still in circulation.**
//! This was called the width-*parity* claim until the width sweep of
//! 2026-08-24 retired the word. Parity does not survive its own controls: width
//! 1032 is even, is not a power of two, is divisible by 8, and behaves like
//! 1024 (+3.61%, 13.5×), while the even width 1026 does not return to 1024's
//! behaviour. Alignment fits every MLP width measured in both directions;
//! oddness fits none of them. Do not reintroduce "parity" here — see
//! `../CLAUDE.md`, *"Parity" was the wrong word*.
//!
//! # The threat, and why it is specific rather than general scepticism
//!
//! A real, maintainer-confirmed fusion regression exists at a **perfectly
//! aligned** width. If a production compiler shows fusion sensitivity at
//! 4096 = 2^12 — divisible by 8, by 128, by everything the alignment reading
//! cares about — then alignment is not the whole story, and there is a
//! confounded variable sitting in plain sight.
//!
//! The confound is **activation complexity**, and it is not a guess: the
//! reporter's own bisection found the problem specific to GELU and *absent with
//! ReLU*. Blaze's own 1024/1025 pair runs GELU on both sides, so nothing
//! measured so far separates "the width changed" from "GELU is doing something
//! at this width that ReLU would not".
//!
//! So this workload isolates the activation ingredient at a width where the
//! alignment reading makes a clean prediction:
//!
//! ```text
//!   alignment says     4096 is maximally aligned → fusion should pay,
//!                      exactly as it does at 1024 and 1032
//!
//!   the report says    a real compiler lost to fusion at this width, and
//!                      only with GELU
//!
//!   so a fusion LOSS here implicates the activation, not the width, and
//!   a fusion WIN here leaves the alignment claim standing on this axis
//! ```
//!
//! Either answer is publishable. Shipping the claim without asking is not.
//!
//! One caveat from inside this repository, kept to a sentence because it is a
//! motivation rather than a finding: attention at width 384 is divisible by 8
//! and by 128 and *still* puts no fusion ahead at 19.2×, so the project already
//! has one measurement showing alignment is not the whole story — which is the
//! reason isolating the activation is worth a file rather than an argument.
//!
//! # Lineage, with its limits stated
//!
//! **Source: `pytorch/pytorch` issue #119611**, opened 2024-02-10, closed
//! 2025-07-11. The reported shape is
//! `nn.Sequential(Linear(4096,4096), LayerNorm([4096]), GELU())`, stacked 10
//! deep, batch 2048, bf16, forward **and backward**.
//!
//! From the report: *"compiled: 12249.492us / eager: 12180.403us ... This
//! is... not ideal. It seems something specific-ish to Gelu - changing it to
//! relu makes `torch.compile` perform better."*
//!
//! Maintainer follow-up (`eellison`, relaying `Chillee`): *"horace says he can
//! get better perf by adjusting `realize_reads_threshold = 10`,
//! `realize_opcount_threshold = 50`."* Still live fifteen months later
//! (`Chillee`, 2024-09-12): *"we're still slower (although we do use less
//! memory)"*.
//!
//! **Packet confidence: Medium, and the reason matters.** The regression is
//! real and independently re-confirmed at two points fifteen months apart by
//! two different maintainers — but the mechanism was never nailed down with a
//! profiler diff. The `realize_reads_threshold` remark is a workaround
//! discovered empirically, not a stated root cause.
//!
//! **Transferability: unclear, not confirmed.** No CUDA-specific mechanism is
//! named in the report at all — no register or warp claim — so there is nothing
//! to discount for Metal. There is equally nothing precise enough to claim as
//! architecture-general. Label it *mechanism unclear, so transferability
//! unclear*, and do not upgrade that on this file's say-so.
//!
//! **Predicted category: uncertain by design.** This is a probe, not a
//! confident prediction, and it is the one family here that would be
//! misrepresented by being given an expected answer.
//!
//! **The original repro is forward and backward; Blaze is forward-only.** Every
//! number this project produces covers roughly a third of a training step, so a
//! null result here is a null result *on the forward pass* and cannot rule out
//! a backward-pass effect. The report's own evidence includes the backward
//! pass, which means this workload reproduces the reported shape without
//! reproducing the reported measurement.
//!
//! # Two construction decisions, both deliberate departures from our idiom
//!
//! **No residual.** The reporter's `nn.Sequential` has none, and `mlp/`'s
//! residual feed-forward stack — the family this is otherwise a copy of — does.
//! Adding one for consistency with our own house style would quietly make this
//! a different graph from the one the report describes, and a null result on a
//! graph nobody reported anything about means nothing. Faithfulness to the
//! report is precisely what lets a null result carry weight. A residual variant
//! is a later experiment, not a default to add now.
//!
//! Stated as the relationship to its neighbour: **this is
//! `mlp/define_residual_feedforward_stack.rs` with the residual removed, the
//! expansion removed (the projection is square, `width → width`), the embed and
//! head projections removed, and the library `nn::LayerNorm` replaced by a
//! hand-rolled decomposition.** The activation is GELU in both.
//!
//! **LayerNorm hand-rolled rather than `nn::LayerNorm`.** This is the
//! load-bearing decision, and getting it wrong would have produced a workload
//! that looks right and poses nothing — the folder invariant *a boundary the
//! workload exists to pose must actually be in the graph*.
//!
//! A normalisation layer in inference mode **does not reduce**. It reads stored
//! statistics out of a buffer and applies a plain affine scale, so the
//! reduction would never appear in the operation graph at all. The fusion
//! engine would see an unbroken elementwise chain, there would be no
//! reduce-then-broadcast boundary to make a decision at, and the run would
//! produce tight, plausible, entirely meaningless timings. So the statistics
//! are computed from the activations, with tensor operations, on every forward
//! pass — training-mode behaviour, which is what the report's own training-step
//! measurement was doing too.
//!
//! # Which GELU, and why that is provenance rather than trivia
//!
//! Activation complexity is the variable under test, so *which* GELU runs is
//! part of the measurement rather than an implementation detail.
//!
//! This file uses `burn::tensor::activation::gelu` — the **exact, erf-based**
//! form, not the tanh approximation. That matches PyTorch's `nn.GELU()`
//! default, which is what the report ran. Burn offers both and they are
//! different graphs: `gelu_approximate` is the tanh form and would pose a
//! different (longer, `powf`-carrying) elementwise chain.
//!
//! Verified against the pinned checkout rather than assumed, because "the
//! library call might be one opaque op" is exactly the failure mode the
//! hand-rolled-norm decision above exists to avoid:
//!
//! ```text
//!   activation::gelu  →  Dispatch::gelu                     unary_float! → B::gelu
//!                        burn-dispatch/src/ops/activation.rs:19
//!
//!   B::gelu           →  div_scalar(√2) → erf → add_scalar(1) → mul → div_scalar(2)
//!                        burn-backend/src/backend/ops/activation.rs:69
//!
//!   Erf               →  FloatOperationIr::Erf, a FUSABLE unary primitive
//!                        burn-ir/src/operation.rs:154
//!                        burn-cubecl-fusion/src/engine/fuser.rs:525 → FuseOp::Erf
//! ```
//!
//! So GELU enters the fusion stream **decomposed into five fusable elementwise
//! operations**, with `erf` a first-class fusable op rather than a barrier that
//! would break the chain from the inside. That is what makes it a plausible
//! carrier of an activation-complexity effect at all, and it matches `mlp/`'s
//! long-standing "~5 elementwise ops" accounting.
//!
//! # The graph
//!
//! ```text
//!               input [batch, width]        width = 4096, maximally aligned
//!                      │
//!    ╔═════════════════▼══════════════════════════════╗
//!    ║  layer                              × depth    ║
//!    ║                                                ║
//!    ║                NO RESIDUAL —                   ║
//!    ║          nothing bypasses this block           ║
//!    ║                                                ║
//!    ║ ┌────────────┐                                 ║
//!    ║ │  project   │  Linear width → width,          ║
//!    ║ │            │  matmul + bias epilogue         ║
//!    ║ └─────┬──────┘                                 ║
//!    ║       ├───────────────┐                        ║
//!    ║       │         ┌─────▼──────┐                 ║
//!    ║       │         │  mean over │ REDUCE          ║
//!    ║       │         │  features  │ [batch, 1]      ║
//!    ║       │         └─────┬──────┘                 ║
//!    ║      (−)◄─────────────┘  BROADCAST             ║
//!    ║       │                                        ║
//!    ║    centred ──┬──────────────┐                  ║
//!    ║       │      │        ┌─────▼──────┐           ║
//!    ║       │      │        │  mean of   │ REDUCE    ║
//!    ║       │      │        │  squares   │ [batch,1] ║
//!    ║       │      │        └─────┬──────┘           ║
//!    ║       │      │        ┌─────▼──────┐           ║
//!    ║       │      │        │sqrt(v+eps) │           ║
//!    ║       │      │        └─────┬──────┘           ║
//!    ║      (÷)◄────┴──────────────┘ BROADCAST        ║
//!    ║       │                                        ║
//!    ║ ┌─────▼──────┐                                 ║
//!    ║ │  ×γ +β     │  per-feature [1, width],        ║
//!    ║ └─────┬──────┘  BROADCAST over batch           ║
//!    ║ ┌─────▼──────┐                                 ║
//!    ║ │    GELU    │  div → erf → add → mul → div    ║
//!    ║ └─────┬──────┘  5 fusable elementwise ops      ║
//!    ╚═══════▼════════════════════════════════════════╝
//!                      │
//!                      ▼
//!             output [batch, width]
//! ```
//!
//! Two chained reductions per layer, as in `group_norm/`, but here they sit
//! directly between a matmul and a long elementwise activation chain — which is
//! the arrangement the report describes and the one attention's win also lives
//! in. Whether Burn offers a merge decision anywhere in it is an open question
//! this file cannot answer: three of the four families added on 2026-08-24
//! discovered exactly one cut point, and a one-cut graph is a comparison of two
//! plans rather than a search. Run the cut-count screen before spending any
//! timing budget here, and read the ops-per-kernel axis if the merge axis turns
//! out to be empty.

use burn::nn::{Linear, LinearConfig};
use burn::prelude::*;
use burn::tensor::Distribution;
use burn::tensor::activation::gelu;

/// How the stack is shaped. Every field is an experiment variable.
///
/// `width` is the one under test and is the reason the family exists, but it
/// stays a parameter rather than becoming a constant so the falsification can
/// be swept against unaligned widths later — 4097 is the obvious follow-up, and
/// hard-coding 4096 would be a measurement that cannot be swept.
#[derive(Debug, Clone)]
pub struct AlignedNormGeluShape {
    pub batch: usize,
    /// The matmul's inner dimension, and the variable the width-alignment claim
    /// is about. **Defaults to 4096 = 2^12 deliberately**: maximally aligned,
    /// so the alignment reading predicts fusion pays here, and the report says
    /// a production compiler lost to fusion at exactly this width.
    pub width: usize,
    pub depth: usize,
    /// Added inside the square root for numerical stability.
    pub epsilon: f32,
}

impl Default for AlignedNormGeluShape {
    fn default() -> Self {
        // Source-faithful: the report's own repro is batch 2048 × depth 10 at
        // width 4096, and departing from it without cause would weaken exactly
        // the faithfulness that lets a null result mean anything.
        //
        // The arithmetic, since this is much larger than anything else in the
        // folder and the size is a deliberate choice rather than an oversight
        // (f32 here; the report is bf16, which halves both figures):
        //
        //   weights, per layer     4096 × 4096 × 4 B  =  64 MiB
        //   weights, all 10        640 MiB resident for the whole run
        //   activation, per layer  2048 × 4096 × 4 B  =  32 MiB
        //   matmul, per layer      2 × 2048 × 4096²   ≈  68.7 GFLOP
        //   matmul, per forward    10 layers          ≈  687 GFLOP
        //
        // That FLOP count clears the ~50 ms floor comfortably at any plausible
        // M5 f32 rate — the folder's rule is that a workload under ~50 ms
        // cannot resolve the 4% effects this project hunts, because per-sample
        // dispersion is roughly fixed while the measured quantity is not. The
        // estimate is arithmetic, not a measurement; the pilot sets the real
        // sample counts.
        //
        // If the 640 MiB of resident weights turns out to be the binding
        // constraint on this machine, cut `depth` first — weights scale with
        // depth while activations do not — and `batch` second, which trades
        // away activation memory without touching the width under test. Cutting
        // `width` is the one knob that destroys the experiment.
        Self {
            batch: 2048,
            width: 4096,
            depth: 10,
            epsilon: 1e-5,
        }
    }
}

impl AlignedNormGeluShape {
    /// True when the width is divisible by 8, which is the property the
    /// width-alignment claim actually tracks — not oddness, and not being a
    /// power of two (width 1032 is neither and behaves as aligned).
    ///
    /// Reported rather than acted on: nothing in the forward path branches on
    /// it. It exists so a run's own output states which side of the claim the
    /// configured shape sits on, instead of leaving the reader to divide.
    pub fn is_vector_aligned(&self) -> bool {
        self.width.is_multiple_of(8)
    }

    pub fn describe(&self) -> String {
        format!(
            "[{}x{}] -> (linear {w}->{w} -> layernorm[{w}] -> gelu) x{} (no residual, width {})",
            self.batch,
            self.width,
            self.depth,
            if self.is_vector_aligned() {
                "8-aligned"
            } else {
                "NOT 8-aligned"
            },
            w = self.width,
        )
    }

    /// Operations per forward pass at the level Burn's fusion engine sees them.
    ///
    /// Per layer, spelled out rather than summarised, because the whole point
    /// of the family is which operations are present:
    ///
    /// ```text
    ///   2   linear        matmul, bias add
    ///   9   layernorm     mean, subtract, square, mean, add epsilon, sqrt,
    ///                     divide, scale by gamma, shift by beta
    ///   5   gelu          div_scalar(√2), erf, add_scalar(1), mul,
    ///                     div_scalar(2) — verified decomposition, see the
    ///                     module doc
    ///  ──
    ///  16   per layer
    /// ```
    ///
    /// No residual add, which is the one-operation difference from `mlp/`'s
    /// block that the family is named for.
    pub fn op_count(&self) -> usize {
        self.depth * 16
    }

    /// Reject a shape that cannot be built, naming the offending values.
    ///
    /// Fails loudly rather than clamping, per the folder invariant. A silent
    /// clamp is worse than a crash here: the run would produce perfectly
    /// respectable timings for a network nobody asked for, and — on a family
    /// whose entire purpose is a claim about one specific width — nothing
    /// downstream would ever reveal that the width under test had been
    /// silently changed.
    pub fn validate(&self) -> Result<(), String> {
        if self.batch == 0 || self.width == 0 || self.depth == 0 {
            return Err(format!(
                "batch, width and depth must be non-zero (batch={}, width={}, depth={})",
                self.batch, self.width, self.depth
            ));
        }
        if self.epsilon <= 0.0 || self.epsilon.is_nan() {
            return Err(format!(
                "epsilon must be positive — it is added inside a square root (epsilon={})",
                self.epsilon
            ));
        }
        Ok(())
    }

    pub fn init(&self, device: &Device) -> AlignedNormGeluStack {
        if let Err(why) = self.validate() {
            panic!("invalid aligned-norm-gelu shape: {why}");
        }
        AlignedNormGeluStack {
            layers: (0..self.depth)
                .map(|_| AlignedNormGeluLayer {
                    project: LinearConfig::new(self.width, self.width).init(device),
                    // Plain tensors rather than registered parameters, matching
                    // `group_norm/`: this project runs forward-only with no
                    // autodiff, and what matters is the shape — [1, width]
                    // broadcasts across the batch, which is what makes the
                    // scale-and-shift a per-feature broadcast rather than an
                    // elementwise multiply by a full-sized tensor.
                    gamma: Tensor::<2>::random([1, self.width], Distribution::Default, device),
                    beta: Tensor::<2>::random([1, self.width], Distribution::Default, device),
                })
                .collect(),
            epsilon: self.epsilon,
        }
    }
}

/// One layer: project, normalise with live statistics, activate. No residual.
pub struct AlignedNormGeluLayer {
    project: Linear,
    gamma: Tensor<2>,
    beta: Tensor<2>,
}

/// A stack of `depth` layers, each `Linear → LayerNorm → GELU`, with nothing
/// bypassing any of them.
pub struct AlignedNormGeluStack {
    layers: Vec<AlignedNormGeluLayer>,
    epsilon: f32,
}

impl AlignedNormGeluStack {
    /// # Shapes
    ///   - input  `[batch, width]`
    ///   - output `[batch, width]`
    ///
    /// Width in equals width out, because the projection is square and there is
    /// no head. The stack can therefore be deepened without reshaping anything,
    /// which is what the report's `nn.Sequential` does.
    pub fn forward(&self, x: Tensor<2>) -> Tensor<2> {
        let mut y = x;
        for layer in &self.layers {
            let projected = layer.project.forward(y);

            // LayerNorm, decomposed. Written out rather than taken from
            // `nn::LayerNorm` so that every operation below is one the fusion
            // engine can see and must make a decision about — see the module
            // doc for why a library call would have deleted the boundary this
            // workload exists to pose.

            // First reduction over the feature axis, then broadcast back.
            // `mean_dim` keeps the reduced dimension, so this is [batch, 1] and
            // broadcasts against [batch, width] without an explicit reshape.
            let mean = projected.clone().mean_dim(1);
            let centred = projected - mean;

            // Second reduction, consuming the first's broadcast output. Written
            // as the mean of squared deviations rather than as a library `var`
            // call, deliberately: a single fused call would hide exactly the
            // reduce → broadcast → reduce → broadcast structure being measured.
            let variance = centred.clone().powf_scalar(2.0).mean_dim(1);
            let normalised = centred / variance.add_scalar(self.epsilon).sqrt();

            // Per-feature affine, broadcasting [1, width] over the batch.
            let scaled = normalised * layer.gamma.clone() + layer.beta.clone();

            // Exact, erf-based GELU — the form PyTorch's `nn.GELU()` runs by
            // default, and the form the source report used. Decomposes into
            // five fusable elementwise operations.
            y = gelu(scaled);
        }
        y
    }
}
