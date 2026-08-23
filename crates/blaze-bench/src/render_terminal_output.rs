//! Terminal presentation.
//!
//! The output of this rig is read by a human on every single run, long before
//! any GUI exists, so it is treated as a deliverable rather than as debug
//! spew. Rules: aligned columns, one idea per block, units always attached,
//! and never a bare number without the thing it should be compared against.

use std::fmt::Write as _;

pub const RESET: &str = "\x1b[0m";
pub const DIM: &str = "\x1b[2m";
pub const BOLD: &str = "\x1b[1m";
pub const CYAN: &str = "\x1b[36m";
pub const GREEN: &str = "\x1b[32m";
pub const YELLOW: &str = "\x1b[33m";
pub const RED: &str = "\x1b[31m";

const WIDTH: usize = 78;

pub fn banner() {
    println!();
    println!("{CYAN}{BOLD}  BLAZE{RESET}{DIM}  ·  contract-guarded adaptive kernel fusion{RESET}");
    println!(
        "{DIM}  v1 feasibility rig — does an alternative plan ever win?{RESET}"
    );
    rule();
}

pub fn rule() {
    println!("{DIM}  {}{RESET}", "─".repeat(WIDTH));
}

pub fn section(title: &str) {
    println!();
    println!("  {BOLD}{title}{RESET}");
    println!("{DIM}  {}{RESET}", "┄".repeat(WIDTH));
}

/// An aligned key/value line. Keys are padded to a fixed column so a block of
/// them reads as a table rather than as a ragged list.
pub fn kv(key: &str, value: &str) {
    println!("  {DIM}{key:<22}{RESET}{value}");
}

pub fn ok(msg: &str) {
    println!();
    println!("  {GREEN}✓{RESET} {msg}");
}

pub fn warn(msg: &str) {
    println!("  {YELLOW}⚠{RESET} {msg}");
}

pub fn fail(msg: &str) {
    println!("  {RED}✗{RESET} {msg}");
}

/// A right-aligned numeric row with its unit attached. Numbers in this rig are
/// never printed bare — a figure without its unit is a future misreading.
pub fn stat_row(label: &str, value: f64, unit: &str) {
    println!("  {DIM}{label:<22}{RESET}{value:>10.4} {DIM}{unit}{RESET}");
}

/// Interpret the measured noise band, because the raw number is useless to a
/// reader who does not already know what it gates.
///
/// The band is the resolution of the instrument. Any later claim that one plan
/// beats another by less than this is not a small win — it is a win that has
/// not been measured. If the band is wide enough, wall-clock timing is simply
/// the wrong instrument for this machine and the design has to change to
/// dispatch counts and GPU timestamps before anything else is built.
pub fn verdict_band(band_pct: f64, iqr_pct: f64) {
    rule();
    if band_pct.is_nan() {
        fail("no samples — nothing can be concluded");
        return;
    }

    println!(
        "  {BOLD}Any plan difference smaller than ±{band_pct:.1}% is unmeasurable here.{RESET}"
    );
    println!(
        "{DIM}  (worst-case band; the interquartile spread of {iqr_pct:.1}% is the typical case){RESET}"
    );
    println!();

    if band_pct < 3.0 {
        ok("Tight enough. Wall-clock timing can resolve the differences v1 is hunting.");
    } else if band_pct < 10.0 {
        warn(&format!(
            "Workable but not comfortable. A gap needs to clear ±{band_pct:.1}% to count."
        ));
        println!(
            "{DIM}    Raise the sample count, or pin to a quieter machine state, before the grid.{RESET}"
        );
    } else {
        fail(&format!(
            "Too noisy for wall-clock at ±{band_pct:.1}%. Change the instrument BEFORE measuring plans."
        ));
        println!(
            "{DIM}    Dispatch counts and per-kernel GPU timestamps are the fallback — they are{RESET}"
        );
        println!(
            "{DIM}    deterministic and immune to thermal drift. Do not tune against this band.{RESET}"
        );
    }
}

/// A horizontal bar, for comparing magnitudes at a glance. `frac` is clamped
/// to 0..=1 and rendered in eighth-blocks so short bars stay distinguishable
/// from empty ones.
pub fn bar(frac: f64, cells: usize) -> String {
    let frac = frac.clamp(0.0, 1.0);
    let eighths = (frac * cells as f64 * 8.0).round() as usize;
    let full = eighths / 8;
    let rem = eighths % 8;

    let mut s = String::new();
    for _ in 0..full {
        s.push('█');
    }
    if rem > 0 && full < cells {
        s.push(['▏', '▎', '▍', '▌', '▋', '▊', '▉'][rem - 1]);
    }
    let drawn = full + usize::from(rem > 0 && full < cells);
    for _ in drawn..cells {
        s.push(' ');
    }
    s
}

/// Render a set of labelled durations as a sorted bar chart, fastest first,
/// each annotated with its percentage difference against `baseline_label`.
/// This is the shape the gate verdict is read off, so it is built to be
/// understood without reading any surrounding prose.
pub fn duration_chart(rows: &[(String, f64)], baseline_label: &str) -> String {
    let mut out = String::new();
    if rows.is_empty() {
        return out;
    }

    let worst = rows.iter().map(|r| r.1).fold(f64::MIN, f64::max);
    let baseline = rows
        .iter()
        .find(|r| r.0 == baseline_label)
        .map(|r| r.1);

    let label_w = rows.iter().map(|r| r.0.len()).max().unwrap_or(8).max(8);

    let mut sorted: Vec<_> = rows.iter().collect();
    sorted.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());

    for (label, ms) in sorted {
        let frac = if worst > 0.0 { ms / worst } else { 0.0 };
        let delta = match baseline {
            Some(base) if base > 0.0 && label != baseline_label => {
                let pct = (ms - base) / base * 100.0;
                let colour = if pct < 0.0 { GREEN } else { YELLOW };
                format!("  {colour}{pct:+.1}%{RESET}")
            }
            Some(_) => format!("  {DIM}baseline{RESET}"),
            None => String::new(),
        };
        let _ = writeln!(
            out,
            "  {label:<label_w$}  {CYAN}{}{RESET}  {ms:>8.4} ms{delta}",
            bar(frac, 28),
        );
    }
    out
}
