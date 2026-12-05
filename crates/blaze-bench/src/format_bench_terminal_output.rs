//! Compact ANSI terminal formatting helpers for `blaze-bench` CLI output.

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
    eprintln!("  {RED}✗{RESET} {msg}");
}

pub fn stat_row(label: &str, value: f64, unit: &str) {
    println!("  {DIM}{label:<22}{RESET}{value:>10.4} {DIM}{unit}{RESET}");
}
