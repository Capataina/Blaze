//! The three benchmark branches.
//!
//! Each has a different control variable, and conflating them produces either
//! an unfair comparison or a meaningless one.
//!
//! ```text
//!   1  OVERHEAD CONTROL   stock burn vs burn-blaze, SAME plan forced in both,
//!      adaptive OFF       adaptive never engages. Any difference is pure patch
//!                         overhead. Earns: "we cost you nothing if you don't
//!                         use us."
//!
//!   2  THE FAIR FIGHT     burn-blaze on adaptive vs stock burn on what a user
//!      adaptive ON        can actually pick — full fusion or none. Blaze is
//!                         charged its full selection overhead, because that is
//!                         the real price. Runs three scenarios, including the
//!                         two where adaptive is expected to LOSE.
//!
//!   3  BLAZE ALONE        no stock burn. The planner across architectures,
//!                         reporting what it chose and why. Where the four
//!                         hand-measured conclusions must reproduce.
//! ```
//!
//! # Why branches 1 and 2 need two binaries
//!
//! Stock Burn and patched Burn are different vendor checkouts, so a single
//! process cannot hold both — the path dependency is fixed at compile time.
//! Those branches are therefore driven from outside: two builds, alternating
//! process invocations, medians compared across rounds. Branch 3 needs only
//! the patched build and runs entirely in-process, which is why it is the one
//! implemented here and the other two are driven by `scripts/`.
//!
//! # Why the losing scenarios are run rather than skipped
//!
//! Branch 2 deliberately includes the cases where adaptive loses: the
//! elementwise chain and the CNN, where the planner collapses onto full fusion
//! and pays selection overhead for nothing. Reporting the losses is what makes
//! the win credible. It also sets up the honest comparison — a stock user does
//! not merely *think* about which setting to use, they have to **run both**, so
//! adaptive's overhead should be measured against the cost of that manual A/B
//! rather than against zero.

pub mod explore_adaptive_selection;
pub mod observe_adaptive_runtime;
