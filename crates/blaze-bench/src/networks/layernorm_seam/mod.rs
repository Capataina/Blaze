//! Isolated LayerNorm seams — the reduction species with the matmul removed.
//!
//! The control for attention's interior win. That result entangles three
//! ingredients — the softmax species, a hard reduction between fusable
//! regions, and repetition down a stack — and this family removes the matmuls
//! and keeps the reduction, so that whatever survives belongs to the boundary
//! rather than to the arithmetic wrapped around it. It stands to `attention/`
//! as `elementwise/` stands to `mlp/`.
//!
//! **Count where the cuts land before reading any timing.** Wave 5's packet
//! establishes from TVM's own source that the norm ops carry no declared fusion
//! pattern and default to `kOpaque`, offering a partition search zero internal
//! decision points at a LayerNorm. Its prediction here is near-zero cuts
//! localised at the mean/variance/normalise seams specifically — so the
//! measurement is `BLAZE_LOG_MERGES=1` first, and cuts *at the seams* is a
//! different finding from cuts anywhere. If Burn forms no seam boundary, that
//! is the answer rather than the absence of one, and it routes this candidate
//! to the ops-per-kernel axis where SE and GroupNorm had to go.
//!
//! The packet flags its own weak link and this family inherits it: CubeCL's
//! fuser was never read and may not share TVM's op-classification design.
//!
//! **The literature points the other way to Blaze's own softmax result, which
//! is why the controlled test is worth building.** Apollo (MLSys '22) Table 3
//! is monotonic toward *full* fusion on BERT sub-graphs, and FusionStitching
//! reports a single merged kernel beating XLA's four on a LayerNorm pattern —
//! but neither ever tested an intermediate partition, so both are compatible
//! with an interior optimum existing and never having been measured. The
//! per-file doc comment carries the quotations, the confidence grades and the
//! caveats; read it before citing either.
//!
//! **Not classified.** No fusion measurement has been run on it and nothing
//! here belongs in the result matrix.

pub mod define_layernorm_seam_stack;
pub use define_layernorm_seam_stack::{LayerNormSeamShape, LayerNormSeamStack};
