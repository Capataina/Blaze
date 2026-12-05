//! Zero-dependency inline ANSI terminal board and line tracer (`#4` Part 2).
//!
//! Renders an inline Homebrew/`uv`-style live candidate board on interactive
//! TTYs (updating in place via `\x1b[NA` without touching the alternate screen
//! or hijacking scrollback), and automatically degrades to plain append-only
//! lines when `stderr` is piped or `NO_COLOR` / `TERM=dumb` is set.
//!
//! # Zero-contamination invariant
//!
//! Every method here runs strictly at phase, pass, or candidate-switch
//! boundaries — never inside timed GPU step windows and never on a background
//! thread.

use crate::define_planner_state::{DropReason, EquivalenceState};
use blaze_core::enumerate_partition_space::{Candidate, CandidateKind, PlanControl};
use burn_std::config::fusion::TraceMode;
use std::fmt::Write as _;
use std::io::{IsTerminal, Write};

/// Maximum candidate rows drawn in the live in-place block so cursor-up
/// repaints never exceed short terminal windows.
const MAX_VISIBLE_LIVE_ROWS: usize = 12;

/// Width of the visual kernel-partition strip (`██████████`, `███│██████`, …).
const KERNEL_MAP_WIDTH: usize = 10;

/// Width of the per-candidate progress bar (`━━━━━━━━━━──────────`).
const PROGRESS_BAR_WIDTH: usize = 14;

/// Horizontal divider width (safe on 80-column terminals).
const RULE_WIDTH: usize = 80;

// Calm ANSI palette: cyan = active row, green = verified win, dim = baseline/queued/dropped, red = reject.
const RESET: &str = "\x1b[0m";
const BOLD: &str = "\x1b[1m";
const DIM: &str = "\x1b[2m";
const CYAN: &str = "\x1b[36m";
const GREEN: &str = "\x1b[32m";
const YELLOW: &str = "\x1b[33m";
const RED: &str = "\x1b[31m";

/// Snapshot of one candidate row handed to the renderer at a boundary.
#[derive(Debug, Clone)]
pub struct CandidateRowSnapshot {
    pub index: usize,
    pub label: String,
    pub kernel_map: String,
    pub is_baseline: bool,
    pub is_active: bool,
    pub dropped: Option<DropReason>,
    pub completed_steps: u64,
    pub total_steps: u64,
    pub mean_ms: Option<f64>,
}

/// Immutable snapshot of the live or settled candidate board.
#[derive(Debug, Clone)]
pub struct BoardSnapshot {
    pub round_number: u32,
    pub merge_boundary_count: usize,
    pub pass: u32,
    pub total_passes: u32,
    pub finalist_round: bool,
    pub settled: bool,
    pub winner_index: Option<usize>,
    pub rows: Vec<CandidateRowSnapshot>,
    pub sampling_steps_paid: u64,
    pub sampling_elapsed_ms: f64,
    pub baseline_mean_ms: Option<f64>,
    pub winner_mean_ms: Option<f64>,
    pub winner_sigma: Option<f64>,
    pub equivalence: EquivalenceState,
    pub next_drift_check_step: u64,
}

/// Effective rendering target resolved from `TraceMode` and terminal environment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OutputChannel {
    Silent,
    InteractiveAnsi,
    PlainLines,
}

/// Stateful renderer attached to [`crate::AdaptivePlanner`].
pub struct TerminalTraceRenderer {
    channel: OutputChannel,
    /// Number of lines currently occupied by the active in-place ANSI block.
    live_block_lines: usize,
    /// Last line-mode pass logged so plain-line output stays compact and non-spammy.
    last_logged_pass: Option<(u32, u32)>,
}

impl TerminalTraceRenderer {
    pub fn new(mode: TraceMode) -> Self {
        let channel = resolve_channel(mode, std::io::stderr().is_terminal());
        Self {
            channel,
            live_block_lines: 0,
            last_logged_pass: None,
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.channel != OutputChannel::Silent
    }

    pub fn emit_warmup_started(&mut self) {
        match self.channel {
            OutputChannel::Silent => {}
            OutputChannel::InteractiveAnsi => {
                self.repaint_live_block(&format!(
                    "{BOLD}{CYAN}BLAZE{RESET}  adaptive fusion · warming up on Burn default…\n"
                ));
            }
            OutputChannel::PlainLines => {
                write_stderr("[blaze] warmup: stabilising on Burn default\n");
            }
        }
    }

    pub fn emit_warmup_complete(
        &mut self,
        steps: usize,
        boundary_count: usize,
        candidate_count: usize,
    ) {
        if self.channel == OutputChannel::PlainLines {
            write_stderr(&format!(
                "[blaze] discover: {boundary_count} merge points after {steps} warmup steps -> sampling {candidate_count} plans\n"
            ));
        }
    }

    pub fn emit_board_update(&mut self, snapshot: &BoardSnapshot) {
        match self.channel {
            OutputChannel::Silent => {}
            OutputChannel::InteractiveAnsi => {
                let text = render_board(snapshot, true);
                self.repaint_live_block(&text);
            }
            OutputChannel::PlainLines => {
                let key = (snapshot.round_number, snapshot.pass);
                if self.last_logged_pass != Some(key) {
                    self.last_logged_pass = Some(key);
                    let dropped = snapshot.rows.iter().filter(|r| r.dropped.is_some()).count();
                    let phase = if snapshot.pass == 0 {
                        "pilot".to_string()
                    } else {
                        format!("pass {}/{}", snapshot.pass, snapshot.total_passes)
                    };
                    write_stderr(&format!(
                        "[blaze] round {} · {} · {} active ({} dropped)\n",
                        snapshot.round_number,
                        phase,
                        snapshot.rows.len().saturating_sub(dropped),
                        dropped
                    ));
                }
            }
        }
    }

    pub fn emit_round_advanced(
        &mut self,
        completed_round: u32,
        winner_label: &str,
        delta_pct: f64,
        next_candidates: usize,
    ) {
        match self.channel {
            OutputChannel::Silent => {}
            OutputChannel::InteractiveAnsi => {
                let line = format!(
                    "{DIM}[blaze] round {completed_round} winner: {winner_label} ({delta_pct:+.1}% vs stock) -> refining across {next_candidates} plans{RESET}\n"
                );
                self.freeze_live_block(&line);
            }
            OutputChannel::PlainLines => {
                write_stderr(&format!(
                    "[blaze] round {completed_round} winner: {winner_label} ({delta_pct:+.1}% vs stock) -> refining across {next_candidates} plans\n"
                ));
            }
        }
    }

    pub fn emit_settled_board(&mut self, snapshot: &BoardSnapshot, finalize: bool) {
        match self.channel {
            OutputChannel::Silent => {}
            OutputChannel::InteractiveAnsi => {
                let text = render_board(snapshot, true);
                self.repaint_live_block(&text);
                if finalize {
                    // Release cursor tracking once settled + verified (or vacuous) so
                    // later drift checks never overwrite intervening application output.
                    self.live_block_lines = 0;
                }
            }
            OutputChannel::PlainLines => {
                write_stderr(&format_settled_plain_summary(snapshot));
            }
        }
    }

    pub fn emit_cache_hit(
        &mut self,
        workload_key: &str,
        plan_label: &str,
        winner_ms: f64,
        baseline_ms: f64,
    ) {
        let delta = if baseline_ms > 0.0 && winner_ms > 0.0 {
            format!(
                " ({:+.1}% vs stock)",
                (winner_ms - baseline_ms) / baseline_ms * 100.0
            )
        } else {
            String::new()
        };
        match self.channel {
            OutputChannel::Silent => {}
            OutputChannel::InteractiveAnsi => {
                self.live_block_lines = 0;
                write_stderr(&format!(
                    "{BOLD}{GREEN}BLAZE{RESET}  cached plan reused [{workload_key}] · {plan_label}{delta} · 0 selection steps\n"
                ));
            }
            OutputChannel::PlainLines => {
                write_stderr(&format!(
                    "[blaze] cache hit [{workload_key}]: {plan_label}{delta} (0 selection steps)\n"
                ));
            }
        }
    }

    pub fn emit_cache_invalidated(&mut self, reason: &str) {
        match self.channel {
            OutputChannel::Silent => {}
            OutputChannel::InteractiveAnsi => {
                self.live_block_lines = 0;
                write_stderr(&format!(
                    "{YELLOW}BLAZE{RESET}  cached plan invalidated · {reason} · re-selecting\n"
                ));
            }
            OutputChannel::PlainLines => {
                write_stderr(&format!(
                    "[blaze] cache invalidated: {reason} -> re-selecting\n"
                ));
            }
        }
    }

    pub fn emit_drift_recheck(&mut self) {
        match self.channel {
            OutputChannel::Silent => {}
            OutputChannel::InteractiveAnsi => {
                self.live_block_lines = 0;
                write_stderr(&format!(
                    "{YELLOW}BLAZE{RESET}  drift horizon reached · checking winner vs runner-up\n"
                ));
            }
            OutputChannel::PlainLines => {
                write_stderr("[blaze] drift: checking winner vs runner-up\n");
            }
        }
    }

    pub fn emit_drift_held(&mut self, next_horizon: u64) {
        match self.channel {
            OutputChannel::Silent => {}
            OutputChannel::InteractiveAnsi => {
                self.live_block_lines = 0;
                write_stderr(&format!(
                    "{GREEN}BLAZE{RESET}  winner ordering held · next drift check in {next_horizon} steps\n"
                ));
            }
            OutputChannel::PlainLines => {
                write_stderr(&format!(
                    "[blaze] drift: ordering held -> next check in {next_horizon} steps\n"
                ));
            }
        }
    }

    pub fn emit_drift_reopen(&mut self) {
        match self.channel {
            OutputChannel::Silent => {}
            OutputChannel::InteractiveAnsi => {
                self.live_block_lines = 0;
                write_stderr(&format!(
                    "{YELLOW}BLAZE{RESET}  drift horizon reached · reopening partition check\n"
                ));
            }
            OutputChannel::PlainLines => {
                write_stderr("[blaze] drift: re-check horizon reached -> reopening selection\n");
            }
        }
    }

    pub fn emit_fallback(&mut self, reason: &str) {
        match self.channel {
            OutputChannel::Silent => {}
            OutputChannel::InteractiveAnsi => {
                let line = format!("{RED}BLAZE{RESET}  fell back to Burn default · {reason}\n");
                self.freeze_live_block(&line);
            }
            OutputChannel::PlainLines => {
                write_stderr(&format!("[blaze] fallback: Burn default ({reason})\n"));
            }
        }
    }

    /// Repaint the active in-place ANSI block in one buffered write.
    fn repaint_live_block(&mut self, block: &str) {
        let mut buf = String::with_capacity(block.len() + 32);
        if self.live_block_lines > 0 {
            let _ = write!(buf, "\x1b[{}A\r\x1b[J", self.live_block_lines);
        }
        buf.push_str(block);
        write_stderr(&buf);
        self.live_block_lines = block.lines().count();
    }

    /// Replace the live block with a permanent summary line and reset cursor tracking.
    fn freeze_live_block(&mut self, line: &str) {
        let mut buf = String::with_capacity(line.len() + 32);
        if self.live_block_lines > 0 {
            let _ = write!(buf, "\x1b[{}A\r\x1b[J", self.live_block_lines);
        }
        buf.push_str(line);
        write_stderr(&buf);
        self.live_block_lines = 0;
    }
}

fn resolve_channel(mode: TraceMode, stderr_is_tty: bool) -> OutputChannel {
    match mode {
        TraceMode::Off => OutputChannel::Silent,
        TraceMode::Lines => OutputChannel::PlainLines,
        TraceMode::Terminal => {
            let no_color = std::env::var_os("NO_COLOR").is_some();
            let dumb_term = std::env::var("TERM").ok().as_deref() == Some("dumb");
            let too_narrow = std::env::var("COLUMNS")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .is_some_and(|cols| cols < RULE_WIDTH);
            if stderr_is_tty && !no_color && !dumb_term && !too_narrow {
                OutputChannel::InteractiveAnsi
            } else {
                OutputChannel::PlainLines
            }
        }
    }
}

fn write_stderr(text: &str) {
    let mut err = std::io::stderr().lock();
    let _ = err.write_all(text.as_bytes());
    let _ = err.flush();
}

/// Plain-English label for a candidate partition (zero internal "veto" jargon).
pub fn plain_candidate_label(candidate: &Candidate) -> String {
    match (&candidate.kind, &candidate.control) {
        (CandidateKind::FullFusion, _) => "full fusion".into(),
        (CandidateKind::NoFusion, _) | (_, PlanControl::DisableFusion) => "no fusion".into(),
        (_, PlanControl::VetoMerges(cuts)) if cuts.is_empty() => "full fusion".into(),
        (_, PlanControl::VetoMerges(cuts)) if cuts.len() == 1 => format!("split @ #{}", cuts[0]),
        (_, PlanControl::VetoMerges(cuts)) if cuts.len() == 2 => {
            format!("split @ #{}, #{}", cuts[0], cuts[1])
        }
        (_, PlanControl::VetoMerges(cuts)) => {
            format!("split {} cuts (#{}…)", cuts.len(), cuts[0])
        }
    }
}

/// Visual 10-cell kernel-partition strip showing how operations group into kernels.
///
/// - `██████████` → full fusion (single merged region)
/// - `███│██████` → partial fusion split at cut position(s)
/// - `▪▪▪▪▪▪▪▪▪▪` → no fusion (every op separate)
pub fn render_kernel_map(candidate: &Candidate, discovered_merges: &[u32]) -> String {
    match (&candidate.kind, &candidate.control) {
        (CandidateKind::FullFusion, _) => "█".repeat(KERNEL_MAP_WIDTH),
        (CandidateKind::NoFusion, _) | (_, PlanControl::DisableFusion) => {
            "▪".repeat(KERNEL_MAP_WIDTH)
        }
        (_, PlanControl::VetoMerges(cuts)) if cuts.is_empty() => "█".repeat(KERNEL_MAP_WIDTH),
        (_, PlanControl::VetoMerges(cuts)) => {
            let mut cells = ['█'; KERNEL_MAP_WIDTH];
            let total = discovered_merges.len().max(1);
            for cut in cuts {
                let rank = discovered_merges
                    .iter()
                    .position(|m| m == cut)
                    .unwrap_or((*cut as usize) % total);
                // Place cuts strictly inside 1..KERNEL_MAP_WIDTH-1 so blocks flank every divider.
                let inner = KERNEL_MAP_WIDTH - 2;
                let slot = 1 + ((rank * inner) / total).min(inner - 1);
                cells[slot] = '│';
            }
            cells.iter().collect()
        }
    }
}

/// Pure renderer producing the 3-zone Homebrew-style board (header, candidate table, footer).
pub fn render_board(snapshot: &BoardSnapshot, color: bool) -> String {
    let mut out = String::with_capacity(1024);
    let rule = "─".repeat(RULE_WIDTH);
    let paint = |code: &str, s: &str| -> String {
        if color {
            format!("{code}{s}{RESET}")
        } else {
            s.to_string()
        }
    };

    // 1. Header
    if snapshot.settled {
        let winner = snapshot
            .winner_index
            .and_then(|i| snapshot.rows.iter().find(|r| r.index == i));
        let headline = match (winner, snapshot.winner_mean_ms, snapshot.baseline_mean_ms) {
            (Some(w), Some(w_ms), Some(b_ms)) if !w.is_baseline && b_ms > 0.0 => {
                let pct = (w_ms - b_ms) / b_ms * 100.0;
                format!(
                    "locked {} · {:.1} ms/step ({:+.1}% vs Burn default)",
                    w.label, w_ms, pct
                )
            }
            (Some(w), Some(w_ms), _) => {
                format!("kept {} · {:.1} ms/step (Burn default)", w.label, w_ms)
            }
            (Some(w), _, _) => format!("locked {}", w.label),
            _ => "settled".into(),
        };
        let _ = writeln!(
            out,
            "{}  {}",
            paint(&format!("{BOLD}{GREEN}"), "BLAZE"),
            headline
        );
    } else {
        let phase = if snapshot.finalist_round {
            "finalist head-to-head".to_string()
        } else {
            format!("round {}", snapshot.round_number)
        };
        let _ = writeln!(
            out,
            "{}  adaptive fusion · {} · {} plans ({} merge points)",
            paint(&format!("{BOLD}{CYAN}"), "BLAZE"),
            phase,
            snapshot.rows.len(),
            snapshot.merge_boundary_count
        );
    }
    let _ = writeln!(out, "{}", paint(DIM, &rule));

    // 2. Column header & rows
    let col3 = if snapshot.settled {
        "RESULT"
    } else {
        "PROGRESS"
    };
    let _ = writeln!(
        out,
        "{}",
        paint(
            DIM,
            &format!(
                "  {:<21} {:<11} {:<19} {:>10}  {:>9}",
                "PLAN", "KERNEL MAP", col3, "STEP TIME", "VS STOCK"
            )
        )
    );

    let (visible, hidden_queued, hidden_dropped) = select_visible_rows(snapshot);
    let baseline_ms = snapshot.baseline_mean_ms.or_else(|| {
        snapshot
            .rows
            .iter()
            .find(|r| r.is_baseline)
            .and_then(|r| r.mean_ms)
    });

    for row in visible {
        let is_winner = snapshot.settled && snapshot.winner_index == Some(row.index);
        let glyph = if is_winner {
            "★"
        } else if matches!(
            row.dropped,
            Some(
                DropReason::PilotCull | DropReason::DuplicatePlan | DropReason::DegradingTrajectory
            )
        ) {
            "✕"
        } else if !snapshot.settled && row.is_active {
            "▸"
        } else if !snapshot.settled && row.completed_steps >= row.total_steps && row.total_steps > 0
        {
            "✓"
        } else {
            "·"
        };

        let middle = if snapshot.settled {
            if is_winner {
                match &snapshot.equivalence {
                    EquivalenceState::Judged {
                        verdict,
                        plans_observed_distinct: true,
                        ..
                    } if verdict.is_acceptable() => "winner · verified".into(),
                    EquivalenceState::Vacuous => "Burn default".into(),
                    _ => "winner".into(),
                }
            } else if row.is_baseline {
                "Burn default".into()
            } else {
                match row.dropped {
                    Some(DropReason::PilotCull) => "dropped in pilot".into(),
                    Some(DropReason::DuplicatePlan) => "duplicate plan".into(),
                    Some(DropReason::DegradingTrajectory) => "degrading".into(),
                    Some(DropReason::FinalistEliminated) | None => "tested".into(),
                }
            }
        } else {
            match row.dropped {
                Some(DropReason::PilotCull) => "━━━  dropped".into(),
                Some(DropReason::DuplicatePlan) => "≡  duplicate".into(),
                Some(DropReason::DegradingTrajectory) => "↘  degrading".into(),
                Some(DropReason::FinalistEliminated) => "tested · out".into(),
                None => render_progress_bar(row.completed_steps, row.total_steps),
            }
        };

        let time_str = match row.mean_ms {
            Some(ms) => format!("{ms:>7.1} ms"),
            None => "       —  ".into(),
        };

        let vs_stock = if row.is_baseline {
            "baseline".to_string()
        } else if let (Some(ms), Some(base)) = (row.mean_ms, baseline_ms)
            && base > 0.0
        {
            let pct = (ms - base) / base * 100.0;
            format!("{pct:+.1}%")
        } else {
            "—".to_string()
        };

        let plain_line = format!(
            "  {} {:<19} {:<11} {:<19} {:>10}  {:>9}",
            glyph,
            truncate(&row.label, 19),
            row.kernel_map,
            truncate(&middle, 19),
            time_str,
            vs_stock
        );

        let styled = if is_winner {
            paint(&format!("{BOLD}{GREEN}"), &plain_line)
        } else if !snapshot.settled && row.is_active {
            paint(CYAN, &plain_line)
        } else if row.dropped.is_some() || row.is_baseline {
            paint(DIM, &plain_line)
        } else {
            plain_line
        };
        let _ = writeln!(out, "{styled}");
    }

    if hidden_queued > 0 || hidden_dropped > 0 {
        let _ = writeln!(
            out,
            "{}",
            paint(
                DIM,
                &format!("  … +{hidden_queued} more plans · {hidden_dropped} dropped")
            )
        );
    }

    // 3. Footer
    let _ = writeln!(out, "{}", paint(DIM, &rule));
    if snapshot.settled {
        let eq_line = format_equivalence_footer(&snapshot.equivalence);
        let payback = format_payback_footer(snapshot);
        let eq_styled = match &snapshot.equivalence {
            EquivalenceState::Judged {
                verdict,
                plans_observed_distinct: true,
                ..
            } if verdict.is_acceptable() => paint(GREEN, &eq_line),
            EquivalenceState::Judged { verdict, .. } if !verdict.is_acceptable() => {
                paint(RED, &eq_line)
            }
            _ => paint(DIM, &eq_line),
        };
        let _ = writeln!(out, "  {eq_styled}{payback}");
        if let Some(saving_line) = format_hourly_saving_line(snapshot) {
            let _ = writeln!(out, "{}", paint(DIM, &format!("    {saving_line}")));
        }
    } else {
        let pass_label = if snapshot.pass == 0 {
            "pilot pass · drops plans >50% slower than Burn default".into()
        } else {
            format!(
                "pass {}/{} · pilot drops plans >50% slower than Burn default",
                snapshot.pass, snapshot.total_passes
            )
        };
        let _ = writeln!(out, "{}", paint(DIM, &format!("  {pass_label}")));
    }

    out
}

fn select_visible_rows(snapshot: &BoardSnapshot) -> (Vec<&CandidateRowSnapshot>, usize, usize) {
    let mut ordered: Vec<&CandidateRowSnapshot> = snapshot.rows.iter().collect();
    if snapshot.settled {
        ordered.sort_by(|a, b| {
            let a_win = snapshot.winner_index == Some(a.index);
            let b_win = snapshot.winner_index == Some(b.index);
            b_win
                .cmp(&a_win)
                .then_with(|| {
                    let is_cull = |d: Option<DropReason>| {
                        matches!(
                            d,
                            Some(
                                DropReason::PilotCull
                                    | DropReason::DuplicatePlan
                                    | DropReason::DegradingTrajectory
                            )
                        )
                    };
                    is_cull(a.dropped).cmp(&is_cull(b.dropped))
                })
                .then_with(|| {
                    let am = a.mean_ms.unwrap_or(f64::INFINITY);
                    let bm = b.mean_ms.unwrap_or(f64::INFINITY);
                    am.total_cmp(&bm)
                })
        });
    }

    if ordered.len() <= MAX_VISIBLE_LIVE_ROWS {
        return (ordered, 0, 0);
    }

    // Preserve baseline, active/winner, and top measured contenders inside the cap.
    let mut chosen: Vec<&CandidateRowSnapshot> = Vec::with_capacity(MAX_VISIBLE_LIVE_ROWS);
    for row in &ordered {
        let pinned = row.is_baseline
            || row.is_active
            || (snapshot.settled && snapshot.winner_index == Some(row.index));
        if pinned && chosen.len() < MAX_VISIBLE_LIVE_ROWS {
            chosen.push(*row);
        }
    }
    for row in &ordered {
        if chosen.len() >= MAX_VISIBLE_LIVE_ROWS {
            break;
        }
        if !chosen.iter().any(|c| c.index == row.index) {
            chosen.push(*row);
        }
    }
    let hidden_dropped = ordered
        .iter()
        .filter(|r| r.dropped.is_some() && !chosen.iter().any(|c| c.index == r.index))
        .count();
    let hidden_queued = ordered.len().saturating_sub(chosen.len() + hidden_dropped);
    (chosen, hidden_queued, hidden_dropped)
}

fn render_progress_bar(done: u64, total: u64) -> String {
    let filled = if total == 0 {
        0
    } else {
        ((done.min(total) as usize) * PROGRESS_BAR_WIDTH) / (total as usize)
    };
    let empty = PROGRESS_BAR_WIDTH.saturating_sub(filled);
    format!("{}{}", "━".repeat(filled), "─".repeat(empty))
}

fn format_equivalence_footer(eq: &EquivalenceState) -> String {
    match eq {
        EquivalenceState::Vacuous => "✓ Burn default active (reference plan)".into(),
        EquivalenceState::Unverified => "○ outputs unverified (no probe supplied)".into(),
        EquivalenceState::Judged {
            verdict,
            plans_observed_distinct: true,
            winner_dispatches,
            reference_dispatches,
        } if verdict.is_acceptable() => format!(
            "✓ outputs match ({winner_dispatches} vs {reference_dispatches} kernels, {})",
            verdict.describe()
        ),
        EquivalenceState::Judged {
            verdict,
            plans_observed_distinct: false,
            ..
        } if verdict.is_acceptable() => {
            format!(
                "○ outputs agreed ({}), but dispatch counts matched",
                verdict.describe()
            )
        }
        EquivalenceState::Judged { verdict, .. } => {
            format!("✕ verification failed ({})", verdict.describe())
        }
    }
}

fn format_payback_footer(snapshot: &BoardSnapshot) -> String {
    let Some(steps) = payback_steps(snapshot) else {
        return String::new();
    };
    format!(" · pays back tuning in {} steps", format_commas(steps))
}

fn format_hourly_saving_line(snapshot: &BoardSnapshot) -> Option<String> {
    let (Some(w_ms), Some(b_ms)) = (snapshot.winner_mean_ms, snapshot.baseline_mean_ms) else {
        return Some(format!(
            "next drift check at step {}",
            format_commas(snapshot.next_drift_check_step)
        ));
    };
    if b_ms <= 0.0 || w_ms >= b_ms {
        return Some(format!(
            "next drift check at step {}",
            format_commas(snapshot.next_drift_check_step)
        ));
    }
    let ratio = w_ms / b_ms;
    let saved_secs = (3600.0 * (1.0 - ratio) - (snapshot.sampling_elapsed_ms / 1_000.0)).max(0.0);
    let mins = (saved_secs / 60.0).floor() as u64;
    let secs = (saved_secs % 60.0).round() as u64;
    Some(format!(
        "est. saving: ~{mins}m {secs:02}s per 1h run · next drift check at step {}",
        format_commas(snapshot.next_drift_check_step)
    ))
}

/// Steps required for per-step savings to repay the net overhead of non-optimal sampling steps.
fn payback_steps(snapshot: &BoardSnapshot) -> Option<u64> {
    let (Some(w_ms), Some(b_ms)) = (snapshot.winner_mean_ms, snapshot.baseline_mean_ms) else {
        return None;
    };
    let saving_per_step = b_ms - w_ms;
    if saving_per_step <= 0.0 || snapshot.sampling_steps_paid == 0 {
        return None;
    }
    // Honest overhead: wall time spent in sampling minus what those steps would
    // have cost under Burn's default plan (floored at 0 if sampling already ran faster).
    let baseline_equivalent_ms = snapshot.sampling_steps_paid as f64 * b_ms;
    let net_overhead_ms = (snapshot.sampling_elapsed_ms - baseline_equivalent_ms).max(0.0);
    Some((net_overhead_ms / saving_per_step).ceil() as u64)
}

fn format_settled_plain_summary(snapshot: &BoardSnapshot) -> String {
    let winner = snapshot
        .winner_index
        .and_then(|i| snapshot.rows.iter().find(|r| r.index == i));
    let label = winner.map(|w| w.label.as_str()).unwrap_or("unknown");
    let timing = match (snapshot.winner_mean_ms, snapshot.baseline_mean_ms) {
        (Some(w), Some(b)) if b > 0.0 => {
            let pct = (w - b) / b * 100.0;
            format!("{w:.1} ms/step ({pct:+.1}% vs stock)")
        }
        (Some(w), _) => format!("{w:.1} ms/step"),
        _ => "rate unmeasured".into(),
    };
    let eq = format_equivalence_footer(&snapshot.equivalence);
    let payback = format_payback_footer(snapshot);
    format!("[blaze] settled: {label} · {timing} · {eq}{payback}\n")
}

fn format_commas(n: u64) -> String {
    let s = n.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, ch) in s.chars().enumerate() {
        let remaining = s.len() - i;
        if i > 0 && remaining.is_multiple_of(3) {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

fn truncate(s: &str, max_chars: usize) -> String {
    let count = s.chars().count();
    if count <= max_chars {
        return s.to_string();
    }
    let mut out: String = s.chars().take(max_chars.saturating_sub(1)).collect();
    out.push('…');
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use blaze_core::EquivalenceVerdict;
    use blaze_core::enumerate_partition_space::enumerate_forward_round;

    #[test]
    fn kernel_map_visualises_full_unfused_and_split_plans() {
        let merges = vec![10, 20, 30, 40, 50];
        let candidates = enumerate_forward_round(&[], &merges, true);

        let full = &candidates[0];
        assert_eq!(plain_candidate_label(full), "full fusion");
        assert_eq!(render_kernel_map(full, &merges), "██████████");

        let split = candidates
            .iter()
            .find(|c| matches!(c.control, PlanControl::VetoMerges(ref v) if v == &[20]))
            .unwrap();
        assert_eq!(plain_candidate_label(split), "split @ #20");
        let map = render_kernel_map(split, &merges);
        assert_eq!(map.chars().count(), KERNEL_MAP_WIDTH);
        assert!(
            map.contains('│'),
            "split map must show a cut divider: {map}"
        );

        let unfused = candidates
            .iter()
            .find(|c| c.kind == CandidateKind::NoFusion)
            .unwrap();
        assert_eq!(plain_candidate_label(unfused), "no fusion");
        assert_eq!(render_kernel_map(unfused, &merges), "▪▪▪▪▪▪▪▪▪▪");
    }

    #[test]
    fn settled_board_sorts_winner_first_and_has_zero_ansi_when_color_off() {
        let snapshot = BoardSnapshot {
            round_number: 1,
            merge_boundary_count: 51,
            pass: 3,
            total_passes: 3,
            finalist_round: false,
            settled: true,
            winner_index: Some(1),
            rows: vec![
                CandidateRowSnapshot {
                    index: 0,
                    label: "full fusion".into(),
                    kernel_map: "██████████".into(),
                    is_baseline: true,
                    is_active: false,
                    dropped: None,
                    completed_steps: 30,
                    total_steps: 30,
                    mean_ms: Some(141.5),
                },
                CandidateRowSnapshot {
                    index: 1,
                    label: "split @ #12".into(),
                    kernel_map: "███│██████".into(),
                    is_baseline: false,
                    is_active: false,
                    dropped: None,
                    completed_steps: 30,
                    total_steps: 30,
                    mean_ms: Some(122.9),
                },
                CandidateRowSnapshot {
                    index: 2,
                    label: "no fusion".into(),
                    kernel_map: "▪▪▪▪▪▪▪▪▪▪".into(),
                    is_baseline: false,
                    is_active: false,
                    dropped: Some(DropReason::PilotCull),
                    completed_steps: 5,
                    total_steps: 30,
                    mean_ms: Some(238.1),
                },
            ],
            sampling_steps_paid: 65,
            sampling_elapsed_ms: 10_200.0,
            baseline_mean_ms: Some(141.5),
            winner_mean_ms: Some(122.9),
            winner_sigma: Some(4.8),
            equivalence: EquivalenceState::Judged {
                verdict: EquivalenceVerdict::BitIdentical,
                plans_observed_distinct: true,
                winner_dispatches: 41,
                reference_dispatches: 58,
            },
            next_drift_check_step: 5_000,
        };

        let rendered = render_board(&snapshot, false);
        assert!(
            !rendered.contains('\x1b'),
            "color=false must emit zero ANSI escapes"
        );
        assert!(rendered.contains("locked split @ #12"));
        assert!(rendered.contains("★ split @ #12"));
        assert!(rendered.contains("41 vs 58 kernels"));
        assert!(rendered.contains("pays back tuning in"));
        let winner_pos = rendered.find("★ split @ #12").unwrap();
        let baseline_pos = rendered.find("full fusion").unwrap();
        assert!(winner_pos < baseline_pos, "winner must sort above baseline");
    }

    #[test]
    fn live_board_caps_visible_rows_for_large_candidate_sets() {
        let rows: Vec<CandidateRowSnapshot> = (0..20)
            .map(|i| CandidateRowSnapshot {
                index: i,
                label: if i == 0 {
                    "full fusion".into()
                } else {
                    format!("split @ #{i}")
                },
                kernel_map: "███│██████".into(),
                is_baseline: i == 0,
                is_active: i == 15,
                dropped: if i >= 16 {
                    Some(DropReason::PilotCull)
                } else {
                    None
                },
                completed_steps: 5,
                total_steps: 30,
                mean_ms: Some(100.0 + i as f64),
            })
            .collect();
        let snapshot = BoardSnapshot {
            round_number: 1,
            merge_boundary_count: 20,
            pass: 1,
            total_passes: 3,
            finalist_round: false,
            settled: false,
            winner_index: None,
            rows,
            sampling_steps_paid: 50,
            sampling_elapsed_ms: 5_000.0,
            baseline_mean_ms: Some(100.0),
            winner_mean_ms: None,
            winner_sigma: None,
            equivalence: EquivalenceState::Unverified,
            next_drift_check_step: 5_000,
        };

        let rendered = render_board(&snapshot, false);
        assert!(
            rendered.contains("▸ split @ #15"),
            "active row must stay pinned"
        );
        assert!(
            rendered.contains("… +"),
            "overflow footer must summarize hidden rows"
        );
        assert!(
            rendered.lines().count() <= MAX_VISIBLE_LIVE_ROWS + 7,
            "live board must stay bounded for safe ANSI cursor-up repaints"
        );
    }

    #[test]
    fn channel_resolution_honours_off_lines_and_non_tty_fallback() {
        assert_eq!(resolve_channel(TraceMode::Off, true), OutputChannel::Silent);
        assert_eq!(
            resolve_channel(TraceMode::Lines, true),
            OutputChannel::PlainLines
        );
        assert_eq!(
            resolve_channel(TraceMode::Terminal, false),
            OutputChannel::PlainLines
        );
    }
}
