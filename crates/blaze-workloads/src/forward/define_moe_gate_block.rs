//! A dense mixture-of-experts gate block — a gating softmax whose output
//! weights a mixture of several expert MLP branches.
//!
//! # What this isolates, and why it is two things rather than one
//!
//! This candidate poses **two hypothesis ingredients at once, deliberately**:
//!
//! 1. **A matmul-sandwiched softmax outside attention.** The gate is
//!    `Linear -> softmax -> weighted sum of matmul outputs`, so the reduction
//!    has a matmul on each side of it — the same structural position the
//!    softmax occupies in attention, which is the one place this project has
//!    found an interior optimum. Attention's win might be a property of
//!    *attention*, or a property of *a reduction between two matmuls*. Those
//!    two readings cannot be told apart from attention alone.
//! 2. **Fan-out / branching topology, which nothing measured so far poses.**
//!    One gate output feeds `experts` independently-fusable expert chains,
//!    which then rejoin at a weighted sum. Every architecture measured in this
//!    repertoire so far is a straight line or a straight line with a residual
//!    around it — none has a real branch, so the question of what a planner
//!    does with sibling chains that share a producer has never been asked here
//!    at all.
//!
//! The second ingredient is the reason to build it even if the first
//! disappoints: a null result on a topology nothing else in the set can pose is
//! still a fact the matrix does not currently hold.
//!
//! # Mechanism
//!
//! Register pressure, applied to a shape that multiplies it by the expert
//! count. Each expert holds a `[batch, width * expansion]` intermediate live
//! across its GELU — the largest tensor in its chain — and the gate weights
//! must stay live across *every* expert body, because the join at the bottom
//! consumes them last. A planner that fuses maximally therefore extends the
//! lifetime of the gate output across the whole fan-out, on top of whatever
//! each expert body already costs it.
//!
//! Confirmed on this hardware rather than imported from CUDA literature: Apple
//! Tech Talk 111373 describes the GPU "lowering occupancy to keep registers on
//! chip", with "excessive eviction and data thrashing" past that point.
//!
//! # Lineage, with its limits stated exactly
//!
//! From the **wave 2 research packet, candidate 3, category (c)**, which
//! describes this structure and argues: "The gating softmax is
//! matmul-sandwiched (gate matmul in, weighted-sum-of-matmul-outputs out),
//! which argues for at least one real cut per layer on the matmul-sandwiched
//! hypothesis."
//!
//! **The gap in the evidence, quoted, because it is load-bearing:** "No
//! fusion-plan-search paper was found studying MoE partition spaces directly;
//! all sources found describe routing/dispatch optimisation... rather than the
//! block-merge question this project asks. This is named as a gap rather than
//! papered over." Nothing below rests on a paper that measured this.
//!
//! **Packet confidence, quoted:** "Medium-low on the specific prediction (full
//! fusion vs no fusion vs intermediate is genuinely a coin flip here),
//! medium-high on the candidate being worth building precisely because it is
//! the one topology gap in the current matrix." Those two grades point in
//! different directions on purpose — the case for building this is the
//! topology, not the prediction.
//!
//! **Weak supporting evidence, labelled weak:** FasterTransformer and SGLang
//! both ship a fused `topk_gating_softmax` kernel. The packet reads this as
//! "weak evidence that the industry treats the gating softmax as worth
//! hand-fusing separately from the expert bodies — consistent with, but not
//! proof of, an interior optimum." It is an observation about what someone
//! chose to hand-write, not a measurement of a partition space.
//!
//! # Dense combination, and why there is no top-k routing
//!
//! **Every expert runs on every token. No top-k, no argmax, no routing.** This
//! is a construction decision with a measurement reason behind it, not a
//! simplification.
//!
//! Top-k routing is **data-dependent control flow**: which expert a token is
//! dispatched to depends on the values in the gate, so the operation graph
//! would vary from step to step as the weights move. Blaze's entire method
//! rests on presenting the fusion engine the same graph on every pass. If the
//! graph varied:
//!
//!   - a plan measured on one step would not be the plan running on the next,
//!     so the selection would be choosing between things that no longer exist;
//!   - the equivalence fingerprint would be comparing the outputs of two
//!     *different* graphs, and any difference it found would be uninterpretable;
//!   - the timing distribution would carry a second source of variance —
//!     which experts happened to be busy — that nothing downstream could
//!     separate from the plan effect it is there to measure.
//!
//! Dense mixing keeps the graph fixed while preserving the whole structure the
//! fusion question is actually about: a gating softmax, a fan-out into expert
//! bodies, and a weighted join. The thing that is dropped is the sparsity,
//! which is an inference-cost property rather than a fusion-topology one.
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
//!    ║ │ gate Linear│  width → experts                 │       ║
//!    ║ └───┬────────┘  matmul + bias                   │       ║
//!    ║ ┌───▼────────┐                                  │       ║
//!    ║ │  softmax   │  REDUCTION over dim 1            │       ║
//!    ║ └───┬────────┘  [batch, experts]                │       ║
//!    ║     │                                           │       ║
//!    ║     │   FAN-OUT — experts independent chains    │       ║
//!    ║     │  ┌──────────┬──────────┬──────────┐       │       ║
//!    ║     │  ▼          ▼          ▼          ▼       │       ║
//!    ║     │ e0         e1         e2         ...      │       ║
//!    ║     │  │          │          │          │       │       ║
//!    ║     │  │  Linear  width → width*expansion       │       ║
//!    ║     │  │  Gelu    ~5 elementwise ops            │       ║
//!    ║     │  │  Linear  width*expansion → width       │       ║
//!    ║     │  ▼          ▼          ▼          ▼       │       ║
//!    ║     └─ Σ  gate[:, e:e+1] * out_e ───────────────┤       ║
//!    ║             │  JOIN, broadcasting the           │       ║
//!    ║             │  per-expert weight over width     │       ║
//!    ║            (+)◄─────────────────────────────────┘       ║
//!    ║             │  residual JOIN                            ║
//!    ╚═════════════▼═══════════════════════════════════════════╝
//!                      │
//!                      ▼
//!              output [batch, width]
//! ```
//!
//! Two structurally different joins per block, which the founding set does not:
//! the weighted sum rejoins `experts` sibling chains that share one producer,
//! and the residual rejoins across the whole block. The first is the new one.

use burn::nn::{Gelu, Linear, LinearConfig};
use burn::prelude::*;
use burn::tensor::activation::softmax;

/// How the stack is shaped. Every field is an experiment variable.
#[derive(Debug, Clone)]
pub struct MoeGateShape {
    pub batch: usize,
    /// Model width — the input and output of every block, so the residual
    /// needs no projection shortcut.
    pub width: usize,
    /// Number of expert branches. This is the knob that moves the **fan-out**,
    /// which is the structural property this family exists to pose, and it
    /// moves total work linearly because the mixture is dense.
    pub experts: usize,
    /// Expert hidden ratio. Moves the size of the live intermediate inside
    /// each expert body without changing the topology around it — the
    /// register-pressure knob, held separate from the fan-out knob on purpose.
    pub expansion: usize,
    pub depth: usize,
}

impl Default for MoeGateShape {
    fn default() -> Self {
        // Sized against two constraints, and the second is the one that is
        // easy to get wrong.
        //
        // SIZE. Band quality tracks workload size: per-sample dispersion is
        // roughly fixed while the measured quantity is not, so a workload
        // under ~50 ms cannot resolve the ~4% effects this project hunts. The
        // dominant term is the expert bodies, at roughly
        //   depth × experts × 4 × batch × width² × expansion  FLOPs
        // which at these values is ~6.9e10 — about 2× the residual MLP's
        // default (~3.4e10 at b256 w1024 d8 e4), so it should land comfortably
        // clear of the floor. Cost scales DIRECTLY with `experts` because
        // every expert sees every token, so 4 is deliberate and more would
        // only multiply runtime for no extra topology.
        //
        // WIDTH ALIGNMENT. 1024 is divisible by 8, and that is a choice rather
        // than a default. This repertoire's sharpest known result is that a
        // matmul-dominated stack flips fusion category on the ALIGNMENT of the
        // matmul's inner dimension — 1024 and 1032 want full fusion, 1025,
        // 1026 and 2049 do not. (Not "parity": 1032 is even, is not a power of
        // two, is divisible by 8, and behaves like 1024, which is the row that
        // settled it.) Sitting on the aligned side keeps that cliff out of the
        // way, so whatever this workload shows is attributable to the gate and
        // the fan-out rather than to a mechanism already understood. Sweeping
        // to an unaligned width later is a separate question worth asking on
        // purpose, not by accident.
        Self {
            batch: 256,
            width: 1024,
            experts: 4,
            expansion: 4,
            depth: 4,
        }
    }
}

impl MoeGateShape {
    pub fn describe(&self) -> String {
        format!(
            "[{}x{}] -> (gate->softmax[{} experts] -> {} x(Linear x{} -> Gelu -> Linear) -> weighted sum + residual) x{}",
            self.batch, self.width, self.experts, self.experts, self.expansion, self.depth
        )
    }

    /// Operations per forward pass at the level Burn's fusion engine sees them.
    ///
    /// Spelled out per block, because the expert count multiplies most of it
    /// and a reader should be able to see that the fan-out is really there
    /// rather than take it on trust:
    ///
    /// ```text
    ///   gate matmul + bias                                    2
    ///   softmax (max, subtract, exp, sum, divide)             4
    ///   per expert:  matmul + bias                            2
    ///                gelu                                    ~5
    ///                matmul + bias                            2   = 9 each
    ///   per expert:  slice the gate column                    1
    ///                broadcast-multiply into the expert out   1
    ///                accumulate into the running sum          1   = 3 each
    ///   residual add                                          1
    /// ```
    ///
    /// The accumulate row is one short of `experts`: the running sum is seeded
    /// with the first expert's weighted output rather than with a zeros tensor,
    /// so there are `experts - 1` adds and not `experts`. Hence the `- 1`
    /// below rather than a flat `7 + 12·experts`. It is one operation per
    /// block, which changes nothing about the plan space and is corrected here
    /// only because an accounting spelled out this explicitly should agree with
    /// the graph it claims to describe.
    pub fn op_count(&self) -> usize {
        self.depth * (7 + self.experts * 12 - 1)
    }

    /// Reject a shape that cannot be built, with the offending values named.
    ///
    /// Fail loudly, never clamp. A clamped shape produces perfectly respectable
    /// timings for a network nobody asked for, and nothing downstream ever
    /// reveals which network was actually measured — which is strictly worse
    /// than a crash.
    ///
    /// `batch` is validated alongside the four the brief names, because a zero
    /// batch is equally fatal and naming it costs nothing.
    pub fn validate(&self) -> Result<(), String> {
        if self.experts == 0 {
            return Err(format!(
                "experts must be non-zero — a mixture with no experts has no fan-out to measure (experts={})",
                self.experts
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

    pub fn init(&self, device: &Device) -> MoeGateStack {
        if let Err(why) = self.validate() {
            panic!("invalid moe gate shape: {why}");
        }
        MoeGateStack {
            blocks: (0..self.depth)
                .map(|_| MoeGateBlock {
                    gate: LinearConfig::new(self.width, self.experts).init(device),
                    experts: (0..self.experts)
                        .map(|_| ExpertBranch {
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

/// One expert body: project up, activate, project down.
///
/// Structurally identical to the residual stack's feed-forward body, and that
/// is deliberate — it keeps the difference between this family and `mlp/`
/// down to the gate and the fan-out, rather than to the expert internals.
pub struct ExpertBranch {
    project_up: Linear,
    project_down: Linear,
}

/// One block: a gating softmax, a dense fan-out into expert branches, a
/// weighted join, and a residual.
pub struct MoeGateBlock {
    gate: Linear,
    experts: Vec<ExpertBranch>,
}

pub struct MoeGateStack {
    blocks: Vec<MoeGateBlock>,
    activation: Gelu,
}

impl MoeGateStack {
    /// # Shapes
    ///   - input  `[batch, width]`
    ///   - output `[batch, width]`
    pub fn forward(&self, x: Tensor<2>) -> Tensor<2> {
        let mut y = x;
        for block in &self.blocks {
            let residual = y.clone();

            // The gate: matmul down to one score per expert, then a reduction
            // across the expert axis. This is the boundary the family exists
            // to pose — a matmul feeds it, and a weighted sum of matmul
            // outputs consumes it.
            let gate = softmax(block.gate.forward(y.clone()), 1);
            let [batch, _] = gate.dims();

            // FAN-OUT. Every expert consumes the same `y`, so these chains are
            // siblings sharing one producer — the topology this family was
            // built to pose, and one the founding set could not.
            let mut mixed: Option<Tensor<2>> = None;
            for (index, expert) in block.experts.iter().enumerate() {
                let hidden = expert.project_up.forward(y.clone());
                let hidden = self.activation.forward(hidden);
                let output = expert.project_down.forward(hidden);

                // The per-expert weight, as a [batch, 1] column broadcast
                // across `width`.
                //
                // `slice` preserves rank, so this is already [batch, 1] and no
                // reshape follows it. That is not a shortcut: a rank-preserving
                // reshape would still be an operation in the graph the fusion
                // engine has to make a decision about, and adding a node that
                // does nothing would pollute the very thing being measured.
                let weight = gate.clone().slice([0..batch, index..index + 1]);

                // JOIN. Accumulating rather than collecting-then-summing keeps
                // the graph a left-leaning chain of adds, which is the shape a
                // real mixture emits.
                let weighted = output * weight;
                mixed = Some(match mixed {
                    Some(running) => running + weighted,
                    None => weighted,
                });
            }

            // Safe by construction: `validate` rejects `experts == 0`, so the
            // loop above always ran at least once. Unwrapping here rather than
            // seeding the accumulator with a zeros tensor is deliberate — a
            // seeded zero would add an extra add per block to the graph.
            let mixed = mixed.expect("validate() guarantees at least one expert");

            y = mixed + residual;
        }
        y
    }
}
