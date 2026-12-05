//! A shared-trunk fan-out block — one reduction feeding several independent
//! consumer chains that rejoin at an unweighted sum.
//!
//! # What this isolates: it is `moe_gate/` with the gate removed
//!
//! This family exists to be a **discriminator**, not a candidate. It is not
//! here because anyone expects it to win; it is here because of what its
//! answer separates.
//!
//! `moe_gate/` measured an intermediate partition winning at −11.35%, the
//! largest interior margin this project has found. That block carries **two**
//! ingredients at once, and its own doc comment says so: a matmul-sandwiched
//! gating softmax, and a fan-out of sibling chains sharing one producer.
//! Either could be producing the win, and the MoE block alone cannot tell them
//! apart.
//!
//! This block is the same topology with the gate deleted:
//!
//! ```text
//!   moe_gate/       reduction + fan-out + GATING SOFTMAX + WEIGHTED join
//!   shared_trunk/   reduction + fan-out +      —         + UNWEIGHTED join
//! ```
//!
//! That is the single controlled difference. There is **no softmax anywhere in
//! this file**, and the join is a plain sum with no per-branch weighting, no
//! slice, and no broadcast multiply. If an intermediate partition still wins
//! here, and its margin still grows with the branch count, then the gating
//! softmax is not the mechanism and the fan-out is.
//!
//! # What already points away from the gate, before this file is measured
//!
//! Two results from the batch-2 attribution work, and neither is settled by
//! this file alone — it is built to be the third leg.
//!
//! **The winning cut is not the softmax.** Boundary ids are *stream
//! positions*, not semantic labels. An op-stream dump shows Burn lowering
//! every `Linear` to `Float::Matmul` → `BaseFloat::Reshape` →
//! `NumericFloat::Add`, so the MoE block's winning boundary `b2` is the bias
//! add of a `Linear` — "refuse to fuse a matmul with its bias-add epilogue" —
//! rather than anything to do with a gating reduction.
//!
//! **The margin grows with fan-out width.** An expert-count sweep on
//! `moe_gate/` measured −6.87% at E=2, −9.69% at E=4 and −11.43% at E=8, all
//! bit-identical, at 7.9–10.7× signal-to-noise. A fixed-size gate is a
//! constant cost while the expert bodies scale linearly, so if the gate were
//! the mechanism the *relative* margin would shrink as E grows. It rises.
//!
//! **And "many Linears in sequence" is not sufficient on its own.** The plain
//! residual MLP has as many `Linear` layers as anything here and does not win
//! an intermediate partition at an aligned width. So the suspected
//! discriminator is the *conjunction* — a Linear-epilogue seam **and** sibling
//! branches sharing a producer — which is exactly what this file poses and
//! nothing else in the repertoire poses without a gate attached.
//!
//! # The trunk is a library `LayerNorm`, and that is checked rather than assumed
//!
//! The folder's invariant is that a boundary a workload exists to pose must
//! actually be in the graph, and that a library call may *hide* the boundary it
//! appears to implement — a normalisation layer in inference mode reads stored
//! statistics and reduces nothing.
//!
//! `LayerNorm` is not that case, and this was checked against the op stream
//! rather than argued from the module's name. It computes its statistics from
//! the activations on every forward pass, and it **decomposes** into the
//! operations that do so:
//!
//! ```text
//!   MeanDim  Sub  Mul  MeanDim  AddScalar  Sqrt  Div  Mul  Add
//!   ↑mean    ↑centre   ↑variance  ↑eps           ↑norm ↑γ  ↑β
//! ```
//!
//! Two reductions and seven elementwise operations, both reductions genuinely
//! present in the graph. Reading the source alone would have got this wrong in
//! the safe-looking direction: `LayerNorm::forward` calls `layer_norm`, which
//! dispatches a single `Dispatch::layer_norm`
//! (`vendor/burn-blaze/crates/burn-tensor/src/tensor/module.rs:721`) with a
//! matching `LayerNorm` variant in `burn-ir`'s operation enum, which reads
//! exactly like one opaque node. It is not one node by the time the fusion
//! engine sees it. The stream is the source of truth here and the enum variant
//! is not, which is worth recording because the same inference is one grep away
//! for the next reader.
//!
//! Nor does the trunk suppress the seams the discriminator needs: `mlp/` uses
//! this same `burn::nn::LayerNorm` and still exposes five merge boundaries at
//! `{2, 7, 9, 11, 12}`.
//!
//! This does not weaken the discriminator, and `mlp/` is the evidence: it uses
//! this same `burn::nn::LayerNorm` and still exposes five merge boundaries at
//! `{2, 7, 9, 11, 12}`. An opaque norm op does not suppress the `Linear`-
//! epilogue seams this file needs to be able to see.
//!
//! # The graph
//!
//! ```text
//!               input [batch, width]
//!                      │
//!    ╔═════════════════▼═══════════════════════════════════════╗
//!    ║  block                                       × depth    ║
//!    ║                                                         ║
//!    ║     x ──────────────────────────────────────────┐       ║
//!    ║     │                                           │       ║
//!    ║ ┌───▼────────┐                                  │       ║
//!    ║ │ LayerNorm  │  TRUNK — ONE reduction stage over │      ║
//!    ║ └───┬────────┘  the width axis (mean then        │      ║
//!    ║     │            variance, so two reduction ops). │      ║
//!    ║     │            NO softmax, here or anywhere.    │      ║
//!    ║     │            [batch, width]                  │       ║
//!    ║     │                                           │       ║
//!    ║     │   FAN-OUT — `heads` independent chains    │       ║
//!    ║     │  ┌──────────┬──────────┬──────────┐       │       ║
//!    ║     │  ▼          ▼          ▼          ▼       │       ║
//!    ║     │ h0         h1         h2         ...      │       ║
//!    ║     │  │          │          │          │       │       ║
//!    ║     │  │  Linear  width → width*expansion       │       ║
//!    ║     │  │  Gelu    ~5 elementwise ops            │       ║
//!    ║     │  │  Linear  width*expansion → width       │       ║
//!    ║     │  ▼          ▼          ▼          ▼       │       ║
//!    ║     └─ Σ  out_h  ──────────────────────────────┤       ║
//!    ║             │  JOIN — a PLAIN SUM. No weights,  │       ║
//!    ║             │  no gate, no slice, no broadcast. │       ║
//!    ║            (+)◄─────────────────────────────────┘       ║
//!    ║             │  residual JOIN                            ║
//!    ╚═════════════▼═══════════════════════════════════════════╝
//!                      │
//!                      ▼
//!              output [batch, width]
//! ```
//!
//! Compare that diagram against `moe_gate/`'s and the whole difference is the
//! two boxes this one does not have: the gate `Linear`, and the softmax. The
//! join arrow is a bare `Σ` where the MoE's is `Σ gate[:, e:e+1] * out_e`.
//!
//! **Unclassified.** Nothing here belongs in the result matrix until a fusion
//! measurement is taken, and the fusion-worth screen comes before any plan
//! comparison: if fused-versus-unfused is inside the noise band, this workload
//! cannot answer the question no matter what the planner does.

use burn::nn::{Gelu, LayerNorm, LayerNormConfig, Linear, LinearConfig};
use burn::prelude::*;

/// How the stack is shaped. Every field is an experiment variable.
#[derive(Debug, Clone)]
pub struct SharedTrunkShape {
    pub batch: usize,
    /// Model width — the input and output of every block, so the residual
    /// needs no projection shortcut and the fan-out is the only structural
    /// thing in the block.
    pub width: usize,
    /// Number of consumer chains hanging off the trunk. This is the knob the
    /// family exists to sweep: the attribution rests on the margin *growing*
    /// with fan-out width, so a family that could not vary it would settle
    /// nothing. Cost scales linearly with it, since every head consumes the
    /// whole trunk output.
    pub heads: usize,
    /// Head hidden ratio. Moves the size of the live intermediate inside each
    /// head without changing the topology around it — held separate from
    /// `heads` on purpose, so register pressure and fan-out width can be
    /// varied independently.
    pub expansion: usize,
    pub depth: usize,
}

impl Default for SharedTrunkShape {
    fn default() -> Self {
        // Sized against two constraints, the same two `moe_gate/` records.
        //
        // SIZE. Band quality tracks workload size: per-sample dispersion is
        // roughly fixed while the measured quantity is not, so a workload
        // under ~50 ms cannot resolve the ~4% effects this project hunts. The
        // dominant term is the head bodies, at roughly
        //   depth × heads × 4 × batch × width² × expansion  FLOPs
        // which at these values is 4 × 2 × 4 × 256 × 1024² × 4 ≈ 3.4e10.
        //
        // The comparable worth citing is not moe's — it is the residual MLP at
        // its CLASSIFIED shape, b256 w1024 d8 e4, which is also ≈3.4e10 and
        // resolved at a ±1.05% band and 5.6× signal-to-noise. So this shape is
        // known to sit clear of the floor by a measured precedent rather than
        // by an estimate. `moe_gate/` at E=4 is ≈6.9e10, twice this; heads=2
        // is deliberately the SMALLEST fan-out that is still a fan-out, since
        // the head count is the axis this family exists to sweep and the sweep
        // should start at its floor rather than in its middle.
        //
        // WIDTH ALIGNMENT. 1024 is divisible by 8, and that is a choice rather
        // than a default. This repertoire's sharpest known result is that a
        // matmul-dominated stack flips fusion category on the ALIGNMENT of the
        // matmul's inner dimension — 1024 and 1032 want full fusion, 1025,
        // 1026 and 2049 do not. (Not "parity": 1032 is even, is not a power of
        // two, is divisible by 8, and behaves like 1024, which is the row that
        // settled it.) Sitting on the aligned side keeps that known cliff out
        // of the way, so whatever this workload shows is attributable to the
        // fan-out topology rather than to a mechanism already understood.
        // Sweeping to an unaligned width later is a separate question worth
        // asking on purpose, not by accident.
        Self {
            batch: 256,
            width: 1024,
            heads: 2,
            expansion: 4,
            depth: 4,
        }
    }
}

impl SharedTrunkShape {
    pub fn describe(&self) -> String {
        format!(
            "[{}x{}] -> (LayerNorm -> {} x(Linear x{} -> Gelu -> Linear) -> sum + residual) x{}",
            self.batch, self.width, self.heads, self.expansion, self.depth
        )
    }

    /// Operations per forward pass at the level Burn's fusion engine sees them.
    ///
    /// Spelled out per block, because the head count multiplies most of it and
    /// a reader should be able to see that the fan-out is really there rather
    /// than take it on trust:
    ///
    /// Every per-construct figure below was read off an actual op-stream dump
    /// of this network rather than assumed from the module names:
    ///
    /// ```text
    ///   LayerNorm  MeanDim Sub Mul MeanDim AddScalar Sqrt Div Mul Add    9
    ///   per head:  Linear  = Matmul + Reshape + Add                      3
    ///              Gelu    = DivScalar Erf AddScalar Mul DivScalar       5
    ///              Linear  = Matmul + Reshape + Add                      3   = 11
    ///   join:      accumulate head outputs                        heads - 1
    ///   residual add                                                     1
    /// ```
    ///
    /// So `9 + 11·heads + (heads − 1) + 1`, which is `12·heads + 9` per block.
    /// At the default `heads = 2, depth = 4` that is 33 per block and **132**
    /// per forward pass.
    ///
    /// Two counting conventions here differ from `moe_gate/`'s, and both are
    /// deliberate because a stale op count is what a boundary id gets
    /// interpreted against:
    ///
    /// - **A `Linear` counts as 3, not 2.** `moe_gate/` counts matmul + bias
    ///   and omits the reshape. The stream shows `Float::Matmul` →
    ///   `BaseFloat::Reshape` → `NumericFloat::Add`, three positions, which is
    ///   also what makes the MoE block's winning boundary `b2` land on a bias
    ///   add. This file follows the stream. `moe_gate/`'s count is left alone
    ///   rather than corrected here — that is its file's change to make.
    /// - **`LayerNorm` counts as 9, not `mlp/`'s ~4.** `mlp/` names its method
    ///   `approximate_op_count` and is entitled to approximate; this one does
    ///   not, so it counts what the stream contains.
    ///
    /// **What is verified and what is not.** The per-construct decompositions
    /// above are observed. The per-pass *total* is arithmetic and is
    /// stream-unverified: a whole-graph differential count was attempted and
    /// abandoned, because Burn's fusion logger reports the contents of *fused
    /// kernels* rather than the pre-fusion operation stream, so its totals move
    /// with the fusion decisions being measured and cannot calibrate a graph
    /// count. Nothing in this family currently depends on the absolute figure:
    /// the boundary ids this graph exposes are small, segment-relative
    /// positions rather than global stream offsets, so unlike `layernorm_seam/`
    /// — where `866 − 434 = 432 = op_count()` identified two ids as per-pass
    /// seam artefacts — there is no cross-pass stride here to check against.
    ///
    /// The join row is one short of `heads`: the running sum is seeded with
    /// the first head's output rather than with a zeros tensor, so there are
    /// `heads - 1` adds and not `heads`. Seeding from zeros would add one
    /// operation per block to the graph being measured, which is the reason
    /// the accumulator is an `Option` below rather than a zeros tensor.
    pub fn op_count(&self) -> usize {
        self.depth * (12 * self.heads + 9)
    }

    /// Reject a shape that cannot be built, with the offending values named.
    ///
    /// Fail loudly, never clamp. A clamped shape produces perfectly respectable
    /// timings for a network nobody asked for, and nothing downstream ever
    /// reveals which network was actually measured — which is strictly worse
    /// than a crash.
    pub fn validate(&self) -> Result<(), String> {
        if self.heads == 0 {
            return Err(format!(
                "heads must be non-zero — a trunk with no consumer chains has no fan-out to measure, which is the one thing this family exists to pose (heads={})",
                self.heads
            ));
        }
        if self.width == 0 || self.depth == 0 || self.expansion == 0 || self.batch == 0 {
            return Err(format!(
                "batch, width, expansion and depth must all be non-zero (batch={}, width={}, expansion={}, depth={})",
                self.batch, self.width, self.expansion, self.depth
            ));
        }
        Ok(())
    }

    pub fn init(&self, device: &Device) -> SharedTrunkStack {
        if let Err(why) = self.validate() {
            panic!("invalid shared trunk shape: {why}");
        }
        SharedTrunkStack {
            blocks: (0..self.depth)
                .map(|_| SharedTrunkBlock {
                    trunk: LayerNormConfig::new(self.width).init(device),
                    heads: (0..self.heads)
                        .map(|_| HeadBranch {
                            project_up: LinearConfig::new(self.width, self.width * self.expansion)
                                .init(device),
                            project_down: LinearConfig::new(
                                self.width * self.expansion,
                                self.width,
                            )
                            .init(device),
                        })
                        .collect(),
                })
                .collect(),
            activation: Gelu::new(),
        }
    }
}

/// One head body: project up, activate, project down.
///
/// Structurally identical to `moe_gate/`'s `ExpertBranch` and to the residual
/// stack's feed-forward body, and that is deliberate — it keeps the difference
/// between this family and its neighbours down to the trunk and the join,
/// rather than to what happens inside a branch.
pub struct HeadBranch {
    project_up: Linear,
    project_down: Linear,
}

/// One block: a reduction trunk, an ungated fan-out, an unweighted join, and a
/// residual.
pub struct SharedTrunkBlock {
    trunk: LayerNorm,
    heads: Vec<HeadBranch>,
}

pub struct SharedTrunkStack {
    blocks: Vec<SharedTrunkBlock>,
    activation: Gelu,
}

impl SharedTrunkStack {
    /// # Shapes
    ///   - input  `[batch, width]`
    ///   - output `[batch, width]`
    pub fn forward(&self, x: Tensor<2>) -> Tensor<2> {
        let mut y = x;
        for block in &self.blocks {
            let residual = y.clone();

            // THE TRUNK. One reduction over the width axis, computed from the
            // activations on this pass rather than read from a stored buffer.
            // There is no softmax here and there is none anywhere else in this
            // file — that absence is the controlled difference against
            // `moe_gate/`.
            let trunk = block.trunk.forward(y);

            // FAN-OUT. Every head consumes the same `trunk`, so these chains
            // are siblings sharing one producer. That is the property under
            // test, and it is the reason `trunk` is cloned per head rather
            // than moved into the first one.
            let mut joined: Option<Tensor<2>> = None;
            for head in &block.heads {
                let hidden = head.project_up.forward(trunk.clone());
                let hidden = self.activation.forward(hidden);
                let output = head.project_down.forward(hidden);

                // THE JOIN. A plain sum. `moe_gate/` slices a gate column here
                // and broadcast-multiplies it into the branch output before
                // accumulating; this does not, and the absence is the point.
                // Accumulating rather than collecting-then-summing keeps the
                // graph a left-leaning chain of adds, matching the MoE block's
                // join shape so the two graphs differ only in the weighting.
                joined = Some(match joined {
                    Some(running) => running + output,
                    None => output,
                });
            }

            // Safe by construction: `validate` rejects `heads == 0`, so the
            // loop above always ran at least once. Unwrapping here rather than
            // seeding the accumulator with a zeros tensor is deliberate — a
            // seeded zero would add an extra add per block to the graph.
            let joined = joined.expect("validate() guarantees at least one head");

            y = joined + residual;
        }
        y
    }
}
