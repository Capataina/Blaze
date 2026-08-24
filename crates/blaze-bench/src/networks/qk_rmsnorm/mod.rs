//! QK-RMSNorm transformer blocks — five reduction sites per block, and a third
//! reduction species.
//!
//! Attention's interior optimum is this project's headline result, and it
//! leaves the mechanism behind it underdetermined: is the win a property of
//! *softmax*, of *any* hard reduction between matmul-adjacent fusable regions,
//! or of *repetition* down a stack? This family holds attention's matmul
//! sandwich fixed and raises the reduction count around it from one to five,
//! four of which are a reduction shape the repertoire did not previously carry.
//!
//! **RMSNorm is neither LayerNorm nor softmax.** It normalises by the root mean
//! square with no mean-centring, so it poses ONE reduction per site rather than
//! LayerNorm's two chained ones. That makes it the cheapest of the three
//! boundaries in live state while still being a genuine reduce-then-broadcast,
//! and it is what lets this family separate two predictions that the existing
//! workloads cannot: whether cut count tracks the NUMBER of reduction sites, or
//! the WEIGHT of each one.
//!
//! The shape is the forward-pass analogue of a maintainer-diagnosed production
//! regression — `pytorch/pytorch` #179423 and its merged fix #179494 — in which
//! over-fusing this exact architecture spilled registers and cost +6.3 ms/step
//! on an H100. **That regression is on the backward pass**, and this project is
//! forward-only, so the packet's grading travels with the citation: high
//! confidence on the mechanism and the shape, both quoted from a merged fix
//! with a working repro; medium on whether the forward pass reproduces a
//! comparable effect. The define file carries the quotations, the caveat and
//! the transferability limit in full.
//!
//! GQA is deliberately dropped and there is no plain-LayerNorm toggle; both
//! choices are argued in the define file's doc.
//!
//! **Not classified.** No fusion measurement has been taken on this family, and
//! nothing here belongs in the result matrix until one has been.

pub mod define_qk_rmsnorm_block;
pub use define_qk_rmsnorm_block::{QkRmsNormBlockShape, QkRmsNormStack};
