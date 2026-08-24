//! Serde types over `assets/classification_matrix.json`, plus the derivations the
//! evidence matrix page draws.
//!
//! **This file is a dated snapshot, and the type system says so.** The bench folder's
//! own classification table is the live view; the campaign behind it CLOSED by owner
//! decision on 2026-08-24, so the snapshot is stable unless a dormant thread reopens. Every
//! derivation here is therefore a statement about the snapshot rather than about the
//! project, and `Provenance::snapshot_commit` is what makes that checkable.
//!
//! Embedded with `include_str!` for the same reason `load_measured_rates` is: the
//! binary has to run from any working directory.

use serde::Deserialize;

const EMBEDDED_MATRIX: &str = include_str!("../../assets/classification_matrix.json");

/// The three categories a settled architecture can land in, plus the one non-category
/// a shape lands in when fusion's own worth is inside the noise band.
///
/// `Unclassifiable` is deliberately not a fourth category. The bench folder's own
/// reading is that the tool reports a no-winner outcome as "the framework's own plan
/// held", which is indistinguishable from a settled full-fusion verdict at a glance,
/// so the distinction is drawn by the reader and by this data rather than by the
/// measuring tool.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Verdict {
    Full,
    Intermediate,
    None,
    Unclassifiable,
}

impl Verdict {
    /// The three real categories, in the order the page lays them out: the rule Burn
    /// already follows, the plans it cannot express, and the case where it is wrong.
    pub const CATEGORIES: [Verdict; 3] = [Verdict::Full, Verdict::Intermediate, Verdict::None];

    /// The heading the category card carries.
    pub fn title(self) -> &'static str {
        match self {
            Verdict::Full => "FULL FUSION",
            Verdict::Intermediate => "INTERMEDIATE",
            Verdict::None => "NO FUSION",
            Verdict::Unclassifiable => "UNRESOLVED",
        }
    }

    /// One line saying what membership of this category means, in the reader's terms
    /// rather than the tool's.
    pub fn meaning(self) -> &'static str {
        match self {
            Verdict::Full => "fusing everything is already the best plan, so Blaze agrees with the framework and charges only its fee",
            Verdict::Intermediate => "a partition in the middle beats both endpoints, so no setting of the framework can reach it",
            Verdict::None => "the framework's fuse-everything rule is actively wrong here, and refusing to fuse is faster",
            Verdict::Unclassifiable => "fusion's own worth is inside the noise band, so no plan comparison on this shape means anything",
        }
    }
}

/// Which instrument took a row. The two are not interchangeable and the page never
/// puts them on one axis without saying so.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Instrument {
    /// `BLAZE_BRANCH=single`: a full plan search, three interleaved rounds.
    Search,
    /// `measure-fusion-worth.sh`: two forced plans alternated, no selection.
    Screen,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ClassificationMatrix {
    pub provenance: Provenance,
    /// How many architectures each category wants. Three: the bar the owner closed the
    /// campaign at on 2026-08-24, superseding the earlier five-per-category ambition.
    pub category_target: usize,
    pub instruments: Vec<InstrumentNote>,
    pub rows: Vec<MatrixRow>,
    pub flippers: Vec<Flipper>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Provenance {
    pub kind: String,
    pub source: String,
    pub snapshot_commit: String,
    pub repo_head_at_snapshot: String,
    pub snapshot_taken: String,
    pub machine: String,
    pub burn_rev: String,
    pub burn_version: String,
    pub autotune: String,
    pub band_definition: String,
    pub fusion_worth_definition: String,
    pub staleness_note: String,
    pub instrument_note: String,
    pub count_rule: String,
    pub contention_note: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct InstrumentNote {
    pub label: String,
    pub short: String,
    pub description: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct MatrixRow {
    pub architecture: String,
    pub arch_label: String,
    pub shape: String,
    /// `"classification"` or `"width_sweep"`; read through [`MatrixRow::instrument`].
    pub instrument: String,
    /// `primary`, `batch_1`, `batch_2`, `batch_axis`, `width` or `occupancy`. The batch-axis rows are a swept
    /// null rather than a classification, which is why they are excluded from the
    /// spread and never counted.
    pub group: String,
    /// Whether this row belongs on the fusion-worth spread. A row with no worth
    /// figure, and every batch-axis row, is excluded.
    pub in_spread: bool,
    pub fusion_worth_pct: Option<f64>,
    pub best_plan: String,
    pub margin_pct: Option<f64>,
    pub band_pct: Option<f64>,
    pub snr: Option<f64>,
    pub snr_label: Option<String>,
    pub verdict: Verdict,
    pub provisional: bool,
    /// Taken from earlier gate work under the same protocol rather than re-measured.
    pub cited: bool,
    #[serde(default)]
    pub repeat_worth_pct: Vec<f64>,
    #[serde(default)]
    pub repeat_band_pct: Vec<f64>,
    pub note: String,
    /// The name the spread chart prints. Kept short deliberately: the chart's label
    /// column is a fixed width, and the first capture of this page clipped
    /// "attention dim 256" and "attention dim 257" to the same visible string, hiding
    /// exactly the distinction the page exists to draw.
    pub short_label: String,
}

impl MatrixRow {
    pub fn instrument(&self) -> Instrument {
        match self.instrument.as_str() {
            "width_sweep" => Instrument::Screen,
            _ => Instrument::Search,
        }
    }

    /// A row counts toward a category only if it settled in one of the three real
    /// categories, and its instrument can actually answer that category's question:
    /// full and intermediate need a plan search, while a no-fusion verdict may come
    /// from a forced-plan screen, which measures unfused-versus-framework directly.
    /// A provisional row has not cleared the bar and an unclassifiable shape resolved
    /// nothing, so neither ever counts.
    pub fn counts(&self) -> bool {
        // A forced-plan screen answers the no-fusion question DIRECTLY: "does the
        // unfused endpoint beat the framework's pick" needs no plan enumeration, so a
        // width-sweep row with a none verdict at real SNR is category evidence, and
        // excluding it is what made this page disagree with the campaign's own tally
        // (it counted attention's no-fusion widths; the old rule here could not). The
        // full and intermediate categories still require a genuine plan search: a
        // screen cannot see an interior optimum, and "full" from a screen only means
        // "beats unfused", not "beats every partition".
        let instrument_qualifies = self.instrument() == Instrument::Search
            || self.verdict == Verdict::None;
        instrument_qualifies && !self.provisional && self.verdict != Verdict::Unclassifiable
    }

    /// The honesty labels this row carries, in the order the page prints them.
    pub fn labels(&self) -> Vec<&'static str> {
        let mut out = Vec::new();
        if self.provisional {
            out.push("PROVISIONAL");
        }
        if self.cited {
            out.push("CITED");
        }
        if self.verdict == Verdict::Unclassifiable {
            out.push("UNRESOLVED");
        }
        if self.instrument() == Instrument::Screen {
            out.push("SCREEN");
        }
        out
    }
}

/// An architecture that changes category along one shape axis. The whole reason a
/// fixed fusion policy cannot be right.
#[derive(Debug, Clone, Deserialize)]
pub struct Flipper {
    pub architecture: String,
    pub label: String,
    pub axis: String,
    pub axis_short: String,
    /// `"well supported"` or `"open"`. Attention's flip is as large as the MLP's and
    /// the mechanism behind it is not established, so the page says so.
    pub claim: String,
    pub mechanism: String,
    pub full_shapes: Vec<String>,
    pub none_shapes: Vec<String>,
    pub flip_between: Vec<String>,
}

/// One category's standing against the sweep's own target.
#[derive(Debug, Clone)]
pub struct CategoryCount {
    pub verdict: Verdict,
    /// Distinct architectures that settled in this category.
    pub settled: Vec<String>,
    /// Distinct architectures with a provisional row here and no settled one. Shown
    /// beside the count and never added to it.
    pub provisional: Vec<String>,
    pub target: usize,
}

impl CategoryCount {
    pub fn met(&self) -> bool {
        self.settled.len() >= self.target
    }
}

impl ClassificationMatrix {
    pub fn load_embedded() -> Self {
        serde_json::from_str(EMBEDDED_MATRIX)
            .expect("bundled assets/classification_matrix.json is malformed")
    }

    /// Distinct architecture-and-verdict pairs, provisional and unclassifiable
    /// excluded; search rows for every category, screen rows for no-fusion only.
    ///
    /// **An architecture that flips category is counted once in each**, which is the
    /// finding rather than a double count: the residual MLP genuinely is a full-fusion
    /// workload at width 1024 and a no-fusion workload at width 1025.
    pub fn counts(&self) -> Vec<CategoryCount> {
        Verdict::CATEGORIES
            .iter()
            .map(|&verdict| {
                let mut settled: Vec<String> = Vec::new();
                for row in self.rows.iter().filter(|r| r.verdict == verdict && r.counts()) {
                    if !settled.contains(&row.architecture) {
                        settled.push(row.architecture.clone());
                    }
                }
                let mut provisional: Vec<String> = Vec::new();
                for row in self.rows.iter().filter(|r| {
                    r.verdict == verdict
                        && r.provisional
                        && r.instrument() == Instrument::Search
                }) {
                    if !settled.contains(&row.architecture)
                        && !provisional.contains(&row.architecture)
                    {
                        provisional.push(row.architecture.clone());
                    }
                }
                CategoryCount {
                    verdict,
                    settled,
                    provisional,
                    target: self.category_target,
                }
            })
            .collect()
    }

    /// The rows that belong on the fusion-worth spread, widest gain first. Both
    /// instruments are present, because the span is the story and cutting it at the
    /// instrument boundary would hide the largest loss in the project.
    pub fn spread_rows(&self) -> Vec<&MatrixRow> {
        let mut rows: Vec<&MatrixRow> = self
            .rows
            .iter()
            .filter(|r| r.in_spread && r.fusion_worth_pct.is_some())
            .collect();
        rows.sort_by(|a, b| {
            b.fusion_worth_pct
                .unwrap()
                .partial_cmp(&a.fusion_worth_pct.unwrap())
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        rows
    }

    /// The widest gain and the widest loss on the spread, which is the sentence the
    /// page leads with.
    pub fn spread_extremes(&self) -> Option<(&MatrixRow, &MatrixRow)> {
        let rows = self.spread_rows();
        Some((*rows.first()?, *rows.last()?))
    }

    /// Rows in a category, in file order, for the category's own card column.
    ///
    /// The batch-axis sweep is excluded for the same reason it is excluded from the
    /// spread: it is a swept null about one axis rather than a classification of an
    /// architecture. Left in, its seven rows all landed in full fusion and made that
    /// column three times longer than its neighbours while adding nothing a reader
    /// could act on. They have their own section instead.
    pub fn rows_in(&self, verdict: Verdict) -> Vec<&MatrixRow> {
        self.rows
            .iter()
            .filter(|r| {
                r.verdict == verdict
                    && r.instrument() == Instrument::Search
                    && r.group != "batch_axis"
            })
            .collect()
    }

    /// The batch-axis sweep, in file order. A null, and the direction is the point.
    pub fn batch_axis_rows(&self) -> Vec<&MatrixRow> {
        self.rows.iter().filter(|r| r.group == "batch_axis").collect()
    }

    /// Search rows that resolved nothing. They get their own home below the three
    /// categories, because dropping them would overstate the result.
    pub fn unresolved(&self) -> Vec<&MatrixRow> {
        self.rows
            .iter()
            .filter(|r| {
                r.instrument() == Instrument::Search && r.verdict == Verdict::Unclassifiable
            })
            .collect()
    }

    /// Every row for one architecture on one instrument, for a flipper's own columns.
    pub fn flipper_rows(&self, architecture: &str, instrument: Instrument) -> Vec<&MatrixRow> {
        self.rows
            .iter()
            .filter(|r| r.architecture == architecture && r.instrument() == instrument)
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_embedded_snapshot_parses_and_is_stamped() {
        let matrix = ClassificationMatrix::load_embedded();
        assert!(!matrix.rows.is_empty(), "the snapshot carries no rows");
        assert_eq!(matrix.provenance.snapshot_commit, "7eb46ea");
        assert_eq!(matrix.provenance.kind, "dated snapshot");
        // Three per category: the owner closed the campaign at that bar on
        // 2026-08-24, superseding the earlier five-per-category ambition.
        assert_eq!(matrix.category_target, 3);
        assert_eq!(matrix.instruments.len(), 2);
    }

    /// Every row has to be readable as a row: a shape, a plan, a note, and a group
    /// the page knows how to place.
    #[test]
    fn every_row_carries_the_fields_the_page_prints() {
        let matrix = ClassificationMatrix::load_embedded();
        for row in &matrix.rows {
            assert!(!row.architecture.is_empty(), "a row has no architecture");
            assert!(!row.shape.is_empty(), "{} has no shape", row.architecture);
            assert!(!row.best_plan.is_empty(), "{} has no plan", row.architecture);
            assert!(
                row.note.len() > 20,
                "{} at {} has no real note",
                row.architecture,
                row.shape
            );
            assert!(
                ["primary", "batch_1", "batch_2", "batch_axis", "width", "occupancy"]
                    .contains(&row.group.as_str()),
                "{} at {} is in unknown group {}",
                row.architecture,
                row.shape,
                row.group
            );
        }
    }

    /// The one rule the whole page's honesty rests on: nothing provisional or
    /// unresolved ever counts, and a screen row counts ONLY toward the no-fusion
    /// category, where a forced-plan screen measures the question directly.
    #[test]
    fn no_provisional_screen_or_unresolved_row_ever_counts() {
        let matrix = ClassificationMatrix::load_embedded();
        for row in &matrix.rows {
            if row.provisional || row.verdict == Verdict::Unclassifiable {
                assert!(
                    !row.counts(),
                    "{} at {} would have been counted",
                    row.architecture,
                    row.shape
                );
            }
            if row.instrument() == Instrument::Screen && row.verdict != Verdict::None {
                assert!(
                    !row.counts(),
                    "{} at {}: a screen row may only ever count as no-fusion evidence",
                    row.architecture,
                    row.shape
                );
            }
        }
    }

    #[test]
    fn the_counts_derive_to_the_snapshots_own_standing() {
        let matrix = ClassificationMatrix::load_embedded();
        let counts = matrix.counts();
        let by = |v: Verdict| {
            counts
                .iter()
                .find(|c| c.verdict == v)
                .expect("every category has a count")
        };

        // Eight architectures settled as full fusion: chain, cnn, se, gn, dws, mlp,
        // lnseam, lngelu. Well over the closed campaign's three-per-category bar,
        // and that imbalance is the recorded story rather than a defect.
        assert_eq!(by(Verdict::Full).settled.len(), 8);
        assert!(by(Verdict::Full).met());

        // Three intermediate: attention, the mixture of experts, and the QK block —
        // which batch 2 resolved at 17.4x after diagnosing batch 1's polluted bands
        // as machine contention. The category the sweep was launched to fill, filled.
        assert_eq!(by(Verdict::Intermediate).settled.len(), 3);
        assert!(by(Verdict::Intermediate).met());
        // The large GEMM stays the one provisional intermediate, counted nowhere.
        assert_eq!(by(Verdict::Intermediate).provisional.len(), 1);

        // Three no-fusion: the residual MLP, the contrastive head, and attention at
        // its off-256 dims — the last counted through the width screen, which
        // measures unfused-versus-framework directly.
        assert_eq!(by(Verdict::None).settled.len(), 3);
        assert!(by(Verdict::None).met());
    }

    /// The residual MLP is a member of two categories at once, and that is the point
    /// rather than a bug in the counting.
    #[test]
    fn the_width_flipper_is_counted_in_both_categories_it_belongs_to() {
        let matrix = ClassificationMatrix::load_embedded();
        let counts = matrix.counts();
        for verdict in [Verdict::Full, Verdict::None] {
            let count = counts.iter().find(|c| c.verdict == verdict).unwrap();
            assert!(
                count.settled.iter().any(|a| a == "mlp"),
                "the residual MLP is missing from {}",
                verdict.title()
            );
        }
    }

    /// The spread is the argument, so its two ends are pinned. A later snapshot may
    /// move them, and this test failing is how anyone finds out.
    #[test]
    fn the_spread_spans_the_two_rows_the_page_claims_it_does() {
        let matrix = ClassificationMatrix::load_embedded();
        let (widest_gain, widest_loss) = matrix.spread_extremes().expect("a non-empty spread");
        assert_eq!(widest_gain.architecture, "chain");
        assert!((widest_gain.fusion_worth_pct.unwrap() - 1525.69).abs() < 0.01);
        assert_eq!(widest_loss.architecture, "attention");
        assert!((widest_loss.fusion_worth_pct.unwrap() + 28.88).abs() < 0.01);
    }

    /// A batch-axis row is a swept null, not a classification, so it never reaches
    /// the spread even though it carries the largest figure in the file.
    #[test]
    fn the_batch_axis_sweep_stays_off_the_spread() {
        let matrix = ClassificationMatrix::load_embedded();
        let biggest = matrix
            .rows
            .iter()
            .filter_map(|r| r.fusion_worth_pct)
            .fold(f64::MIN, f64::max);
        assert!(biggest > 3700.0, "the batch sweep's own peak is missing");
        for row in matrix.spread_rows() {
            assert_ne!(row.group, "batch_axis");
            assert!(row.fusion_worth_pct.unwrap() < 3000.0);
        }
    }

    /// A clipped label on the spread is the defect this field exists to prevent, so the
    /// two properties that stop it are pinned: short enough for the chart's own label
    /// column, and unique among the rows that share the chart.
    #[test]
    fn every_spread_row_has_a_short_and_unique_label() {
        let matrix = ClassificationMatrix::load_embedded();
        let mut seen: Vec<&str> = Vec::new();
        for row in matrix.spread_rows() {
            assert!(
                !row.short_label.is_empty() && row.short_label.chars().count() <= 15,
                "{:?} is too long for the chart's label column",
                row.short_label
            );
            assert!(
                !seen.contains(&row.short_label.as_str()),
                "two spread rows both print {:?}",
                row.short_label
            );
            seen.push(&row.short_label);
        }
        // The four attention widths are the page's sharpest evidence and must stay
        // distinguishable from each other.
        for width in ["attn d256 *", "attn d257 *", "attn d258 *", "attn d384 *"] {
            assert!(seen.contains(&width), "{width} is missing from the spread");
        }
    }

    #[test]
    fn both_flippers_are_present_and_name_their_two_sides() {
        let matrix = ClassificationMatrix::load_embedded();
        assert_eq!(matrix.flippers.len(), 2);
        for flipper in &matrix.flippers {
            assert!(!flipper.full_shapes.is_empty());
            assert!(!flipper.none_shapes.is_empty());
            assert_eq!(flipper.flip_between.len(), 2);
            assert!(
                ["well supported", "open"].contains(&flipper.claim.as_str()),
                "unknown claim strength {}",
                flipper.claim
            );
        }
        // The MLP's mechanism is established and attention's is not. Collapsing the
        // two would be the exact over-claim the bench folder warns about.
        let attention = matrix
            .flippers
            .iter()
            .find(|f| f.architecture == "attention")
            .unwrap();
        assert_eq!(attention.claim, "open");
    }

    /// The sweep rows are still reachable, just not as category cards. Dropping them
    /// from the page entirely would be the opposite mistake.
    #[test]
    fn the_batch_axis_sweep_is_off_the_category_cards_and_still_has_a_home() {
        let matrix = ClassificationMatrix::load_embedded();
        for verdict in Verdict::CATEGORIES {
            for row in matrix.rows_in(verdict) {
                assert_ne!(row.group, "batch_axis", "{} leaked onto a card", row.shape);
            }
        }
        let sweep = matrix.batch_axis_rows();
        assert_eq!(sweep.len(), 7);
        assert!(sweep.iter().any(|r| r.architecture == "mlp"));
        assert!(sweep.iter().any(|r| r.architecture == "chain"));
    }

    #[test]
    fn the_unresolved_rows_have_a_home_rather_than_being_dropped() {
        let matrix = ClassificationMatrix::load_embedded();
        let unresolved = matrix.unresolved();
        assert!(!unresolved.is_empty());
        assert!(unresolved.iter().all(|r| r.architecture == "gemm"));
    }

    /// No em dash may reach user-visible copy, and every note on this page is copy.
    #[test]
    fn no_note_in_the_snapshot_carries_an_em_dash() {
        let matrix = ClassificationMatrix::load_embedded();
        for row in &matrix.rows {
            assert!(!row.note.contains('\u{2014}'), "{} has an em dash", row.shape);
        }
        for flipper in &matrix.flippers {
            assert!(!flipper.mechanism.contains('\u{2014}'));
        }
        assert!(!matrix.provenance.staleness_note.contains('\u{2014}'));
        assert!(!matrix.provenance.instrument_note.contains('\u{2014}'));
        assert!(!matrix.provenance.count_rule.contains('\u{2014}'));
        assert!(!matrix.provenance.contention_note.contains('\u{2014}'));
    }
}
