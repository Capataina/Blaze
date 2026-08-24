//! The per-run trace: JSON Lines, written as the run happens.
//!
//! # Why a file rather than the terminal
//!
//! The protocol is 27 runs across two binaries and three `burn.toml`
//! configurations. Nothing downstream — the crossover arithmetic, the GUI's
//! bundled rates, the write-up's tables — can be reconstructed from a terminal
//! scrollback, and a summary printed at the end cannot carry the *texture* the
//! forecast's uncertainty envelope needs. So every step inside the measurement
//! window is a line.
//!
//! # Why hand-rolled and not serde
//!
//! This file is included by source into `blaze-baseline`, which sits outside
//! the workspace, carries its own lockfile and depends on pristine Burn. Every
//! dependency added here has to be added there identically or the two arms stop
//! being the same program. Four escape cases and a `format!` are cheaper than
//! that coupling, and the output is small enough to check by eye.
//!
//! # The line kinds
//!
//! ```text
//!   header    once, first. What ran, where, and under what.
//!   event     a state transition worth a timestamp — planner status, the
//!             equivalence verdict, the phase change.
//!   step      one per step inside the measurement window; one per tenth step
//!             outside it. Carries `readback`, so the steps that paid for a
//!             loss figure can be excluded from a timing analysis rather than
//!             quietly inflating it.
//!   summary   once, last. The run's own verdict on itself.
//! ```
//!
//! A reader that does not recognise a `kind` should skip the line rather than
//! fail: the set is expected to grow.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

/// Escape a string for a JSON double-quoted scalar.
///
/// The four cases that actually occur here are quotes, backslashes, newlines
/// and tabs — planner descriptions and file paths. Control characters below
/// 0x20 are escaped as `\u00XX` rather than passed through, because a raw
/// control byte makes the line unparseable by a strict reader while looking
/// fine in a terminal.
fn escape(value: &str) -> String {
    let mut out = String::with_capacity(value.len() + 2);
    for c in value.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

/// One JSON value, in the two shapes this trace needs.
///
/// Deliberately not a general JSON model: a trace line is a flat map of scalars,
/// and anything that wanted nesting would be a sign the schema had drifted into
/// something a reader has to parse rather than scan.
pub enum Field {
    Text(String),
    Number(f64),
    Integer(i64),
    Flag(bool),
}

impl Field {
    fn render(&self) -> String {
        match self {
            Field::Text(s) => format!("\"{}\"", escape(s)),
            // Non-finite floats have no JSON representation. `null` is the
            // honest rendering: a NaN loss is a real event, and writing it as
            // `0` or `1e999` would either hide it or produce a line no parser
            // accepts.
            Field::Number(n) if !n.is_finite() => "null".into(),
            Field::Number(n) => format!("{n:.6}"),
            Field::Integer(i) => i.to_string(),
            Field::Flag(b) => b.to_string(),
        }
    }
}

pub fn text(value: impl Into<String>) -> Field {
    Field::Text(value.into())
}
pub fn number(value: f64) -> Field {
    Field::Number(value)
}
pub fn count(value: usize) -> Field {
    Field::Integer(value as i64)
}
pub fn flag(value: bool) -> Field {
    Field::Flag(value)
}

/// Renders one JSON object line from an ordered field list.
pub fn render_line(kind: &str, fields: &[(&str, Field)]) -> String {
    let mut out = String::from("{\"kind\":\"");
    out.push_str(&escape(kind));
    out.push('"');
    for (key, value) in fields {
        out.push_str(",\"");
        out.push_str(&escape(key));
        out.push_str("\":");
        out.push_str(&value.render());
    }
    out.push('}');
    out
}

/// The trace sink.
///
/// A run with no `--trace` gets [`TraceWriter::none`], which discards. That is
/// deliberate rather than making the field optional at every call site: a
/// trace-less run and a traced run must execute the same code path, or the
/// smoke stops predicting what the protocol will do.
pub struct TraceWriter {
    sink: Option<BufWriter<File>>,
}

impl TraceWriter {
    pub fn none() -> Self {
        Self { sink: None }
    }

    /// Open a trace file, creating parent directories.
    pub fn create(path: &Path) -> Result<Self, String> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("could not create {}: {e}", parent.display()))?;
            }
        }
        let file =
            File::create(path).map_err(|e| format!("could not open {}: {e}", path.display()))?;
        Ok(Self {
            sink: Some(BufWriter::new(file)),
        })
    }

    /// Write one line.
    ///
    /// A failed write is reported to stderr once per occurrence and does not
    /// stop the run. Losing a trace is bad; killing a measurement that is
    /// otherwise proceeding correctly, because a disk filled up, is worse — and
    /// the run's own stdout summary still carries the headline numbers.
    pub fn write(&mut self, kind: &str, fields: &[(&str, Field)]) {
        let Some(sink) = self.sink.as_mut() else {
            return;
        };
        let line = render_line(kind, fields);
        if let Err(e) = writeln!(sink, "{line}") {
            eprintln!("trace write failed: {e}");
        }
    }

    /// Flush before the process exits.
    ///
    /// `BufWriter` flushes on drop and swallows the error while doing it, so
    /// the last few lines of a trace can vanish silently. Called explicitly at
    /// the end of every run.
    pub fn finish(&mut self) {
        if let Some(sink) = self.sink.as_mut() {
            if let Err(e) = sink.flush() {
                eprintln!("trace flush failed: {e}");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_line_is_a_flat_object_with_kind_first() {
        let line = render_line(
            "step",
            &[("step", count(3)), ("step_ms", number(1.5)), ("readback", flag(true))],
        );
        assert_eq!(
            line,
            "{\"kind\":\"step\",\"step\":3,\"step_ms\":1.500000,\"readback\":true}"
        );
    }

    #[test]
    fn quotes_backslashes_and_newlines_survive_a_round_trip_as_escapes() {
        // Planner descriptions contain quotes ("kept the framework's plan"),
        // and Windows-style paths contain backslashes. An unescaped one makes
        // the whole line unparseable, which loses the run rather than a field.
        let line = render_line("event", &[("detail", text("say \"hi\"\\ok\nnext"))]);
        assert!(line.contains("\\\"hi\\\""), "{line}");
        assert!(line.contains("\\\\ok"), "{line}");
        assert!(line.contains("\\nnext"), "{line}");
        assert!(!line.contains('\n'), "a raw newline broke the line: {line}");
    }

    #[test]
    fn a_control_character_is_escaped_rather_than_emitted_raw() {
        let line = render_line("event", &[("detail", text("a\u{0007}b"))]);
        assert!(line.contains("\\u0007"), "{line}");
    }

    #[test]
    fn a_non_finite_number_becomes_null_rather_than_an_unparseable_token() {
        // A diverged loss is the case this exists for. `NaN` and `inf` are not
        // JSON, and emitting them would make the run's own failure the thing
        // that stops anyone reading about it.
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let line = render_line("step", &[("loss", number(bad))]);
            assert_eq!(line, "{\"kind\":\"step\",\"loss\":null}");
        }
    }

    #[test]
    fn an_empty_field_list_is_still_a_valid_object() {
        assert_eq!(render_line("summary", &[]), "{\"kind\":\"summary\"}");
    }

    #[test]
    fn a_discarding_writer_accepts_everything_and_keeps_nothing() {
        // The no-trace path must execute the same call sites as the traced one.
        let mut writer = TraceWriter::none();
        writer.write("step", &[("step", count(1))]);
        writer.finish();
    }
}
