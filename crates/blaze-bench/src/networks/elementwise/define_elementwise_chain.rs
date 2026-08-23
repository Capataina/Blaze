//! A long chain of elementwise operations — the sharpest available test of
//! whether *partial* fusion ever beats *full* fusion.
//!
//! # Why this workload exists
//!
//! The residual MLP gave a flat answer: all 32 legal partitions landed within
//! 2% of each other, while the unfused endpoint won by 18%. The reason, in
//! hindsight, is that the MLP is **matmul-dominated**. Matmuls are
//! compute-bound and CubeCL already autotunes them hard, so the fusion
//! decision was arguing over a small slice of the runtime.
//!
//! Kernel fusion's entire mechanism is *avoiding memory round-trips on
//! intermediate tensors*. Its wins therefore live in **memory-bound
//! elementwise chains**, which is precisely what this workload is and what
//! the MLP was not.
//!
//! # The mechanism this is built to expose
//!
//! The operator-fusion literature identifies a specific, well-documented
//! trade-off that a chain like this should exhibit and a matmul stack should
//! not:
//!
//! ```text
//!   ops fused   →   memory traffic saved   →   FASTER
//!   ops fused   →   register pressure up   →   spills to local memory
//!                                          →   SLOWER, sharply
//! ```
//!
//! Each additional fused operation extends the lifetime of inputs, temporaries
//! and partial sums, so register allocation pressure climbs until values spill.
//! Reported crossovers sit around three or so fused kernels, beyond which
//! bandwidth saturation, register pressure and occupancy drops bite.
//!
//! If partial fusion beats full fusion anywhere, it should be here: fuse a
//! few, win; fuse all twenty, spill. And crucially the optimum would then be
//! an **interior** point, which is exactly the thing the MLP failed to show
//! and the thing Blaze's whole thesis needs.
//!
//! # The graph
//!
//! ```text
//!   input [batch, width]
//!        │
//!        ▼
//!   ┌─────────────────────────────────────────────┐
//!   │  link 1:   y = tanh(y * a + b)              │
//!   │  link 2:   y = tanh(y * a + b)              │   × depth
//!   │    ...                                      │
//!   │  link N:   y = tanh(y * a + b)              │
//!   └─────────────────────────────────────────────┘
//!        │
//!        ▼
//!   output [batch, width]
//!
//!   every link is 3 elementwise ops, every arrow is a legal cut,
//!   and NOTHING here is compute-bound
//! ```
//!
//! No matmuls at all, deliberately. There is no tuned kernel underneath to
//! absorb a bad fusion decision, so what is measured is the fusion decision.

use burn::prelude::*;
use burn::tensor::Distribution;
use burn::tensor::activation::tanh;

/// Shape of the chain. `depth` is the experiment's main variable: it directly
/// sets how many operations a maximally-fusing planner will try to pack into
/// one kernel, and therefore how hard it pushes on the register file.
#[derive(Debug, Clone)]
pub struct ElementwiseChainShape {
    pub batch: usize,
    pub width: usize,
    /// Number of links. Each link is three elementwise operations.
    pub depth: usize,
}

impl Default for ElementwiseChainShape {
    fn default() -> Self {
        Self {
            batch: 256,
            width: 1024,
            depth: 16,
        }
    }
}

impl ElementwiseChainShape {
    pub fn describe(&self) -> String {
        format!(
            "[{}x{}] -> (mul, add, tanh) x{} -> [{}x{}]",
            self.batch, self.width, self.depth, self.batch, self.width
        )
    }

    /// Elementwise operations per forward pass. Reported so the size of the
    /// fusable region is visible rather than implied.
    pub fn op_count(&self) -> usize {
        self.depth * 3
    }
}

/// The chain's parameters, allocated once so the timed region contains only
/// the arithmetic.
pub struct ElementwiseChain {
    scale: Tensor<2>,
    shift: Tensor<2>,
    depth: usize,
}

impl ElementwiseChainShape {
    pub fn init(&self, device: &Device) -> ElementwiseChain {
        // Broadcast row vectors rather than full matrices: this keeps the
        // parameters tiny so the workload stays genuinely memory-bound on the
        // *activation* tensor, which is the thing fusion is deciding about.
        ElementwiseChain {
            scale: Tensor::<2>::random([1, self.width], Distribution::Default, device),
            shift: Tensor::<2>::random([1, self.width], Distribution::Default, device),
            depth: self.depth,
        }
    }
}

impl ElementwiseChain {
    pub fn forward(&self, x: Tensor<2>) -> Tensor<2> {
        let mut y = x;
        for _ in 0..self.depth {
            y = tanh(y * self.scale.clone() + self.shift.clone());
        }
        y
    }
}
