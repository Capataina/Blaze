//! GEMM epilogue stack — a shallow, matmul-dominated MLP with a fused
//! elementwise epilogue between large GEMMs.
//!
//! A reconstruction of this project's original five-operation workload
//! (`matmul -> relu -> matmul -> relu -> matmul`), deleted when it was
//! replaced with the residual feed-forward stack because it was too small to
//! answer the project's general question. It is not too small to answer a
//! narrower one: at batch 1024 x width 512 it produced this project's
//! reproduced 21.5% unfused win (root `CLAUDE.md` decision record), and this
//! file is that shape's permanent home rather than a one-off measurement with
//! no source behind it.
//!
//! **Category (a) candidate — no fusion wins.** The 2026-08-24 research packet
//! grades the underlying claim "Medium — Colfax CUTLASS notes: 'replacing
//! cuBLAS for an individual GEMM may not always be profitable'", and notes it
//! matches this project's own measurement on this exact shape.
//!
//! **Not classified by this addition.** This family is built and smoke-tested
//! only; it does not re-run the 21.5% measurement, and nothing here belongs in
//! the result matrix until a fresh measurement is taken on this file's
//! definition specifically.

pub mod define_gemm_epilogue_stack;
pub use define_gemm_epilogue_stack::{GemmEpilogueShape, GemmEpilogueStack};
