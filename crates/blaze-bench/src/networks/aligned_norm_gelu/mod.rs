//! Aligned-width LayerNorm → GELU stacks — the falsification test.
//!
//! Every other family here was built to find something. This one was built to
//! try to break something the project already believes, before that belief
//! ships in a paper.
//!
//! The belief is the **width-alignment claim**: that fusion-plan optimality
//! flips on the alignment of the matmul's inner dimension. It rests on the
//! residual MLP wanting full fusion at width 1024 (+5.83%) and losing 16.94% to
//! it at width 1025 — one unit apart, opposite verdicts, both sides clean.
//! (Earlier project wording called this the width-*parity* claim; the
//! 2026-08-24 width sweep retired that word, because width 1032 is even, is not
//! a power of two, is divisible by 8, and behaves like 1024. See
//! `../CLAUDE.md`.)
//!
//! The threat is that a real, maintainer-confirmed fusion regression exists at
//! a perfectly **aligned** width — `pytorch/pytorch` #119611, at 4096 = 2^12 —
//! and the reporter's own bisection found it specific to GELU and absent with
//! ReLU. If a production compiler loses to fusion at a maximally aligned width,
//! alignment is not the whole story and the confounded variable is **activation
//! complexity**. Blaze's own 1024/1025 pair runs GELU on both sides, so nothing
//! measured so far separates the two ingredients.
//!
//! This stack isolates the activation at a width where the alignment reading
//! makes a clean prediction. A fusion loss here implicates the activation; a
//! fusion win leaves the alignment claim standing on this axis. Either answer
//! is publishable — shipping the claim without asking is not.
//!
//! It is `mlp/`'s residual feed-forward stack with the residual stripped, the
//! projection made square, the embed and head removed, and `nn::LayerNorm`
//! replaced by a hand-rolled decomposition. The no-residual choice is
//! faithfulness to the report rather than an oversight: our own idiom has a
//! residual and the reported `nn.Sequential` does not, and only the faithful
//! graph makes a null result mean anything. The hand-rolled statistics are the
//! usual reason — an inference-mode normalisation layer reads stored buffers
//! and never reduces, which would delete the boundary while still producing
//! plausible timings.
//!
//! **Not classified, and deliberately carrying no predicted category.** The
//! packet grades this *uncertain by design — a probe, not a confident
//! prediction*, with medium confidence in the source and **unclear**
//! transferability: no CUDA-specific mechanism is named in the report, so there
//! is nothing to discount for Metal and equally nothing precise enough to claim
//! as architecture-general. Nothing here belongs in the result matrix until a
//! fusion measurement is taken. The source repro also covers the backward pass
//! and Blaze is forward-only, so this reproduces the reported shape without
//! reproducing the reported measurement.

pub mod define_aligned_norm_gelu_stack;
pub use define_aligned_norm_gelu_stack::{AlignedNormGeluShape, AlignedNormGeluStack};
