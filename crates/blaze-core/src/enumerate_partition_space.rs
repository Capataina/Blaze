//! Every legal way to cut a graph into kernels.
//!
//! # What a candidate is
//!
//! Burn forms fused blocks and then greedily merges adjacent ones wherever the
//! merge is legal. A *partition boundary* exists exactly where a merge did not
//! happen, so refusing a specific merge is how a different partition is
//! requested. Each refusable merge is a **cut point**, and a candidate is a
//! subset of them.
//!
//! ```text
//!   operations:   o1  o2  o3  o4  o5  o6  o7
//!   cut points:      b1  b2  b3  b4  b5  b6
//!
//!   cut nothing      [o1 o2 o3 o4 o5 o6 o7]         ← what Burn always picks
//!   cut b1,b4,b5     [o1][o2 o3 o4][o5][o6 o7]      ← FOUR clusters
//!   cut everything   [o1][o2][o3][o4][o5][o6][o7]
//! ```
//!
//! A candidate is therefore many clusters, not one blob — the winning attention
//! plan is two cuts in two places, producing three clusters. Enumerating every
//! subset of `n` cut points covers every possible clustering, which is why the
//! space is `2ⁿ` and why it can be exhausted rather than sampled on real
//! graphs: the residual MLP exposed five cut points, the attention stack five.
//!
//! # Why cut points are discovered rather than guessed
//!
//! An earlier version vetoed boundaries by position modulus, assuming block
//! positions were spread across the graph's several hundred operations. They
//! are not — the real boundaries on the residual MLP were {2, 7, 9, 11, 12},
//! all small. The modulus almost never landed on one, so five "different"
//! strides produced fused-block counts of 262/264/264/264/264 and four
//! fictitious wins at about 1.2%.
//!
//! The lesson is encoded in the type: [`CutPoint`] values come from
//! [`crate::WorkloadRunner::discover_cut_points`], which instruments a real run
//! and reports the merges Burn actually accepted. Nothing here invents one.

/// A refusable merge, identified by the stream position of the later block.
pub type CutPoint = u32;

/// How the runner should be told to produce this candidate.
///
/// Kept abstract so the core never learns Burn's configuration surface. The
/// adapter maps `VetoMerges` onto the veto mask plus a generation bump, and
/// `DisableFusion` onto whatever switch its framework uses.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PlanControl {
    /// Refuse the named merges; everything else fuses as Burn would.
    VetoMerges(Vec<CutPoint>),
    /// Fuse nothing at all.
    ///
    /// A separate variant rather than "veto every cut point", because they are
    /// genuinely different plans and conflating them would be a measurement
    /// error. Vetoing every merge still leaves each individual block fused
    /// internally — measured: with all eight merges vetoed, 262 fused blocks
    /// remained — whereas disabling fusion produces none at all.
    DisableFusion,
}

/// Where a candidate sits in the space, which is what the final report
/// categorises by.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CandidateKind {
    /// Fuse everything legal. What Burn picks today, always.
    FullFusion,
    /// Fuse nothing.
    NoFusion,
    /// Somewhere in between — the case Burn cannot express at all.
    Intermediate,
}

impl CandidateKind {
    pub fn label(&self) -> &'static str {
        match self {
            CandidateKind::FullFusion => "full fusion",
            CandidateKind::NoFusion => "no fusion",
            CandidateKind::Intermediate => "intermediate",
        }
    }
}

#[derive(Debug, Clone)]
pub struct Candidate {
    pub id: usize,
    pub kind: CandidateKind,
    pub control: PlanControl,
}

impl Candidate {
    /// Is this the baseline — what the framework would have done unaided?
    pub fn is_baseline(&self) -> bool {
        matches!(self.control, PlanControl::VetoMerges(ref v) if v.is_empty())
    }

    /// The clustering this candidate produces, rendered against the full cut
    /// point list. The report's most important line, because it is the only
    /// place a reader sees *what was actually done* rather than a mask number.
    ///
    /// # The model, which the first version got wrong
    ///
    /// `n` cut points divide the graph into `n + 1` **segments**, and a veto at
    /// cut `i` separates segment `i` from segment `i + 1`. Rendering the cut
    /// points themselves as the group contents — the first attempt — silently
    /// loses the first cut, because there is no separator position before the
    /// first element. Two genuinely different plans then displayed identically,
    /// which in a report whose whole job is showing what differs is worse than
    /// printing nothing.
    ///
    /// Segments are shown as indices; the cut points that produced the splits
    /// are named alongside, since a reader needs both — the shape of the
    /// partition and which decisions made it.
    pub fn render_clusters(&self, all_cuts: &[CutPoint]) -> String {
        let segments = all_cuts.len() + 1;
        match &self.control {
            PlanControl::DisableFusion => (0..segments)
                .map(|_| "[·]".to_string())
                .collect::<Vec<_>>()
                .concat(),
            PlanControl::VetoMerges(cuts) => {
                let mut out = String::from("[0");
                for (i, b) in all_cuts.iter().enumerate() {
                    if cuts.contains(b) {
                        out.push_str(&format!("][{}", i + 1));
                    } else {
                        out.push_str(&format!(" {}", i + 1));
                    }
                }
                out.push(']');
                out
            }
        }
    }

    /// Which cut points this candidate refuses, for the report.
    pub fn cuts(&self) -> Vec<CutPoint> {
        match &self.control {
            PlanControl::DisableFusion => Vec::new(),
            PlanControl::VetoMerges(v) => v.clone(),
        }
    }
}

/// Beyond this many cut points, enumerate a sampled subset rather than all
/// `2ⁿ`. Chosen so the exhaustive case stays exhaustive on every graph measured
/// so far — five cut points on both the MLP and the attention stack — while a
/// pathological graph cannot produce a combinatorial explosion during a live
/// training run.
const EXHAUSTIVE_LIMIT: usize = 10;

/// Build the candidate set for a discovered set of cut points.
///
/// Always includes both endpoints regardless of what the middle looks like:
/// the framework's own pick, so the comparison has a real baseline rather than
/// a remembered number, and the fully-unfused plan, which measurement shows
/// wins outright on some workloads — by 19% on an MLP at width 1025.
pub fn enumerate(cut_points: &[CutPoint]) -> Vec<Candidate> {
    let mut candidates = Vec::new();
    let mut push = |kind, control| {
        let id = candidates.len();
        candidates.push(Candidate { id, kind, control });
    };

    // The baseline first, so it is always id 0 and always present.
    push(CandidateKind::FullFusion, PlanControl::VetoMerges(Vec::new()));

    if cut_points.len() <= EXHAUSTIVE_LIMIT {
        // Every non-empty subset. `1..2^n` skips the empty set, already pushed.
        for bits in 1u64..(1u64 << cut_points.len()) {
            let cuts: Vec<CutPoint> = cut_points
                .iter()
                .enumerate()
                .filter(|(i, _)| bits >> i & 1 == 1)
                .map(|(_, b)| *b)
                .collect();
            push(CandidateKind::Intermediate, PlanControl::VetoMerges(cuts));
        }
    } else {
        // Too many to exhaust. Sample structurally rather than randomly: every
        // single cut, every adjacent pair, and the all-cuts extreme. Random
        // sampling would make a negative result unreproducible, and a negative
        // result is one of the outcomes this has to be able to report.
        for b in cut_points {
            push(
                CandidateKind::Intermediate,
                PlanControl::VetoMerges(vec![*b]),
            );
        }
        for pair in cut_points.windows(2) {
            push(
                CandidateKind::Intermediate,
                PlanControl::VetoMerges(pair.to_vec()),
            );
        }
        push(
            CandidateKind::Intermediate,
            PlanControl::VetoMerges(cut_points.to_vec()),
        );
    }

    push(CandidateKind::NoFusion, PlanControl::DisableFusion);
    candidates
}

/// Whether the enumeration covered the whole space, which the report must say
/// out loud. "No intermediate won" means something quite different when the
/// space was exhausted than when it was sampled.
pub fn was_exhaustive(cut_points: &[CutPoint]) -> bool {
    cut_points.len() <= EXHAUSTIVE_LIMIT
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exhaustive_space_is_two_to_the_n_plus_the_unfused_endpoint() {
        let cuts = vec![2, 7, 9, 11, 12];
        let c = enumerate(&cuts);
        // 2^5 subsets (including the empty baseline) plus DisableFusion.
        assert_eq!(c.len(), 32 + 1);
        assert!(c[0].is_baseline());
        assert_eq!(c.last().unwrap().kind, CandidateKind::NoFusion);
    }

    #[test]
    fn baseline_is_present_even_with_no_cut_points() {
        // A graph Burn never merges — the CNN measured exactly zero accepted
        // merges — must still yield a comparable baseline and endpoint.
        let c = enumerate(&[]);
        assert_eq!(c.len(), 2);
        assert!(c[0].is_baseline());
        assert_eq!(c[1].kind, CandidateKind::NoFusion);
    }

    #[test]
    fn a_cut_at_the_first_boundary_is_visible() {
        // The first version of `render_clusters` emitted separators only
        // *between* cut points, so a veto at the first one produced no visible
        // change and two different plans displayed identically. In a report
        // whose entire job is showing what differs, that is worse than printing
        // nothing at all.
        let all = vec![1, 2, 4, 5, 6];
        let cut_first = Candidate {
            id: 1,
            kind: CandidateKind::Intermediate,
            control: PlanControl::VetoMerges(vec![1]),
        };
        let cut_none = Candidate {
            id: 0,
            kind: CandidateKind::FullFusion,
            control: PlanControl::VetoMerges(Vec::new()),
        };
        assert_ne!(
            cut_first.render_clusters(&all),
            cut_none.render_clusters(&all)
        );
    }

    #[test]
    fn every_distinct_candidate_renders_distinctly() {
        // Stronger than the above: across the whole enumerated space, no two
        // different cut sets may collide in the rendering.
        let all = vec![1, 2, 4, 5, 6];
        let mut seen = std::collections::HashSet::new();
        for c in enumerate(&all) {
            if matches!(c.control, PlanControl::DisableFusion) {
                continue;
            }
            let rendered = c.render_clusters(&all);
            assert!(
                seen.insert(rendered.clone()),
                "two candidates render identically as {rendered}"
            );
        }
    }

    #[test]
    fn large_spaces_are_sampled_structurally_not_randomly() {
        let cuts: Vec<CutPoint> = (0..20).collect();
        assert!(!was_exhaustive(&cuts));
        let a = enumerate(&cuts);
        let b = enumerate(&cuts);
        // Reproducible: a negative result has to be re-runnable.
        assert_eq!(a.len(), b.len());
        assert!(a.len() < 1 << 20);
    }
}
