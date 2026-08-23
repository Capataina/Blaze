//! Rendering what the planner decided, and why.
//!
//! The report is read by a person on every run, so it is treated as a
//! deliverable rather than as debug output. Three properties it has to have:
//!
//! **The clustering is shown, not encoded.** A mask number tells a reader
//! nothing. `[b1 b2][b3][b4 b5]` tells them exactly which operations ended up
//! in which kernel, which is the actual decision being made.
//!
//! **Losers are visible with their reasons.** A report listing only its winner
//! cannot distinguish "the space was searched and the baseline held" from "the
//! search was broken", and this project has produced the second condition three
//! times while it looked like the first.
//!
//! **The win is projected into terms someone acts on.** A percentage is
//! abstract; "your 1-hour training becomes 57 minutes, and selection paid for
//! itself after 14 seconds" is a decision.

use crate::enumerate_partition_space::CandidateKind;
use crate::select_winning_plan::SelectionReport;
use std::fmt::Write as _;
use std::time::Duration;

/// Durations a reader is likely to recognise, for the projection table.
const PROJECTIONS: [(&str, u64); 4] = [
    ("1 minute", 60),
    ("10 minutes", 600),
    ("1 hour", 3_600),
    ("8 hours", 28_800),
];

pub fn render(report: &SelectionReport) -> String {
    let mut out = String::new();
    let w = &mut out;

    let _ = writeln!(w, "  workload   {}", report.workload);
    let _ = writeln!(
        w,
        "  space      {} cut points → {} candidates, {}",
        report.cut_points.len(),
        report.outcomes.len(),
        if report.exhaustive {
            "EXHAUSTIVE"
        } else {
            "sampled (space too large to exhaust)"
        }
    );
    if report.duplicate_count > 0 {
        let _ = writeln!(
            w,
            "  duplicates {} candidate(s) executed identically to another and were\n             not timed — the control did not reach them",
            report.duplicate_count
        );
    }

    render_cut_point_legend(w, report);
    render_candidate_table(w, report);
    render_verdict(w, report);

    out
}

fn render_cut_point_legend(w: &mut String, report: &SelectionReport) {
    if report.cut_points.is_empty() {
        let _ = writeln!(
            w,
            "\n  This graph exposes no refusable merges, so the only distinguishable\n  plans are the framework's own and fusing nothing at all."
        );
        return;
    }
    let _ = writeln!(w);
    let _ = write!(w, "  cut points ");
    for b in &report.cut_points {
        let _ = write!(w, "b{b} ");
    }
    let _ = writeln!(
        w,
        "\n             (a cut splits the kernel at that point; a candidate is\n              any subset of them, so many clusters, not one)"
    );
}

fn render_candidate_table(w: &mut String, report: &SelectionReport) {
    let _ = writeln!(w);
    // 14 wide, because "intermediate" is 12 characters and a column that its
    // own labels overrun makes the table unreadable exactly where it matters.
    let _ = writeln!(
        w,
        "  {:<14}{:<26}{:>11}{:>8}{:>10}   {}",
        "plan", "clusters", "median", "band", "vs base", "notes"
    );
    let _ = writeln!(w, "  {}", "-".repeat(100));

    // Timed candidates first, fastest to slowest; then everything that never
    // reached timing, so the eye lands on results before exclusions.
    let mut timed: Vec<_> = report
        .outcomes
        .iter()
        .filter(|o| o.median_ms.is_some())
        .collect();
    timed.sort_by(|a, b| {
        a.median_ms
            .unwrap()
            .partial_cmp(&b.median_ms.unwrap())
            .unwrap()
    });

    for o in timed {
        let clusters = o.candidate.render_clusters(&report.cut_points);
        let clusters = truncate(&clusters, 25);
        let median = o.median_ms.unwrap();
        let band = o.band_pct.unwrap_or(f64::NAN);
        let delta = o.delta_vs_baseline_pct.unwrap_or(0.0);

        let note = if o.candidate.is_baseline() {
            "<== FRAMEWORK'S OWN PICK".to_string()
        } else if let Some(r) = &o.reject {
            r.describe()
        } else {
            format!(
                "** WINS ** {}",
                o.equivalence
                    .as_ref()
                    .map(|e| e.describe())
                    .unwrap_or_default()
            )
        };

        let _ = writeln!(
            w,
            "  {:<14}{:<26}{:>8.3} ms{:>7.2}%{:>9.2}%   {}",
            o.candidate.kind.label(),
            clusters,
            median,
            band,
            delta,
            note
        );
    }

    let untimed: Vec<_> = report
        .outcomes
        .iter()
        .filter(|o| o.median_ms.is_none())
        .collect();
    if !untimed.is_empty() {
        let _ = writeln!(w);
        let _ = writeln!(w, "  not timed:");
        for o in untimed {
            let _ = writeln!(
                w,
                "    {:<24}{}",
                truncate(&o.candidate.render_clusters(&report.cut_points), 23),
                o.reject
                    .as_ref()
                    .map(|r| r.describe())
                    .unwrap_or_else(|| "—".into())
            );
        }
    }
}

fn render_verdict(w: &mut String, report: &SelectionReport) {
    let _ = writeln!(w);
    let _ = writeln!(w, "  {}", "=".repeat(96));

    let Some(winner) = &report.winner else {
        let _ = writeln!(
            w,
            "  CHOSE      the framework's own plan — nothing beat it past the noise band."
        );
        let _ = writeln!(
            w,
            "             {}",
            if report.exhaustive {
                "The space was exhausted, so this is settled for this graph."
            } else {
                "The space was sampled, so a better plan may exist unsearched."
            }
        );
        let _ = writeln!(
            w,
            "  COST       {} spent selecting, for no gain.",
            human(report.selection_cost)
        );
        return;
    };

    let kind = report.winner_kind.unwrap_or(CandidateKind::Intermediate);
    let _ = writeln!(
        w,
        "  CHOSE      {}  —  {}",
        kind.label().to_uppercase(),
        winner.render_clusters(&report.cut_points)
    );
    if !winner.cuts().is_empty() {
        let cuts = winner
            .cuts()
            .iter()
            .map(|b| format!("b{b}"))
            .collect::<Vec<_>>()
            .join(" + ");
        let _ = writeln!(w, "             by refusing to merge at {cuts}");
    }

    if let (Some(s), Some(b)) = (report.speedup_pct, report.band_pct) {
        let snr = report.signal_to_noise().unwrap_or(0.0);
        let _ = writeln!(
            w,
            "  SPEEDUP    {s:.2}% faster than the framework's pick  (band ±{b:.2}%, {snr:.1}× signal-to-noise)"
        );
    }
    if let Some(e) = &report.equivalence {
        let _ = writeln!(w, "  NUMERICS   {}", e.describe());
    }

    let _ = writeln!(
        w,
        "  SELECTION  {} to find it",
        human(report.selection_cost)
    );
    match report.break_even() {
        Some(be) => {
            let _ = writeln!(
                w,
                "  WORTH IT   if you train for longer than {}",
                human(be)
            );
        }
        None => {
            let _ = writeln!(w, "  WORTH IT   never — the winner is not actually faster");
        }
    }

    render_projections(w, report);
}

fn render_projections(w: &mut String, report: &SelectionReport) {
    let (Some(base), Some(win)) = (report.baseline_ms, report.winner_ms) else {
        return;
    };
    if win >= base {
        return;
    }
    let ratio = win / base;

    let _ = writeln!(w);
    let _ = writeln!(w, "  what that means for a real run:");
    for (label, secs) in PROJECTIONS {
        let before = Duration::from_secs(secs);
        // The selection cost is paid once, so it is added rather than scaled.
        let after = Duration::from_secs_f64(secs as f64 * ratio)
            + report.selection_cost;
        let saved = before.as_secs_f64() - after.as_secs_f64();
        if saved <= 0.0 {
            let _ = writeln!(
                w,
                "    {label:<12} → no gain; selection costs more than it saves at this length"
            );
        } else {
            let _ = writeln!(
                w,
                "    {:<12} → {:<12} saving {}",
                label,
                human(after),
                human(Duration::from_secs_f64(saved))
            );
        }
    }
}

fn truncate(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        s.to_string()
    } else {
        let mut t: String = s.chars().take(max.saturating_sub(1)).collect();
        t.push('…');
        t
    }
}

fn human(d: Duration) -> String {
    let s = d.as_secs_f64();
    if s < 1.0 {
        format!("{:.0} ms", s * 1e3)
    } else if s < 60.0 {
        format!("{s:.1} s")
    } else if s < 3600.0 {
        format!("{} min {:02.0} s", (s / 60.0) as u64, s % 60.0)
    } else {
        format!("{} h {:02.0} min", (s / 3600.0) as u64, (s % 3600.0) / 60.0)
    }
}
