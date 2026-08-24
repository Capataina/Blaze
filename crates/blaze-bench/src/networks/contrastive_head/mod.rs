//! Contrastive similarity heads — the matmul-softmax-matmul sandwich, alone.
//!
//! The architecture built to separate two readings of this project's headline
//! result. Attention's interior optimum was attributed to a reduction sitting
//! between two matmuls; attention also carries Q/K/V projections, per-head
//! structure and a `[batch, seq, seq]` score matrix, and **nothing measured so
//! far tells those apart**. This family keeps the sandwich and removes the
//! rest, so a result either generalises the mechanism or narrows the claim.
//!
//! The softmax runs over the **batch** dimension of a square `[batch, batch]`
//! similarity matrix rather than over a sequence axis, which makes batch the
//! only quadratic dimension and therefore the lever that moves both cost and
//! the softmax's share of the runtime.
//!
//! Two things about its standing, stated here because they are easy to
//! overstate elsewhere. The mechanism's extension beyond attention is an
//! **inference the research packets flag as unconfirmed**, not a finding — no
//! source checked addresses the question. And wave 2 deprioritised an isolated
//! contrastive head, on an objection this design answers by stacking the
//! similarity block to depth and keeping the encoder trunk to one layer.
//! `define_contrastive_similarity_head.rs` carries both arguments in full.
//!
//! **Unclassified.** No fusion measurement has been taken on this workload.
//! Nothing about it belongs in the result matrix until one has been, and a
//! null here is as publishable as a win.

pub mod define_contrastive_similarity_head;
pub use define_contrastive_similarity_head::{ContrastiveHead, ContrastiveHeadShape};
