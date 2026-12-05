//! Typed JSON Lines training trace writer backed by `serde_json`.
//!
//! Emits flat JSON objects with `"kind"` first so every downstream parser
//! (`scripts/rebuild-results-rollup.py`, ad-hoc `jq`) sees an invariant schema.
//! Non-finite floating-point values (`NaN`, `±inf`) serialise explicitly as
//! JSON `null` rather than failing or emitting unparseable tokens.

use serde_json::{Map, Number, Value};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

/// One scalar field on a JSONL trace record.
pub enum Field {
    Text(String),
    Number(f64),
    Integer(i64),
    Flag(bool),
}

impl Field {
    fn to_json_value(&self) -> Value {
        match self {
            Field::Text(s) => Value::String(s.clone()),
            Field::Number(n) if !n.is_finite() => Value::Null,
            Field::Number(n) => {
                // Round to 6 decimal places to keep trace files compact and deterministic.
                let rounded = (n * 1e6).round() / 1e6;
                Number::from_f64(rounded)
                    .map(Value::Number)
                    .unwrap_or(Value::Null)
            }
            Field::Integer(i) => Value::Number(Number::from(*i)),
            Field::Flag(b) => Value::Bool(*b),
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

/// Render a single flat JSON object line with `"kind"` first.
pub fn render_line(kind: &str, fields: &[(&str, Field)]) -> String {
    // serde_json's Map preserves insertion order when `preserve_order` is off only
    // alphabetically, so build the flat JSON object with serde_json::to_string per
    // value while guaranteeing `"kind"` is always the first key for fast scanning.
    let mut out = String::with_capacity(64 + fields.len() * 24);
    out.push_str("{\"kind\":");
    out.push_str(&serde_json::to_string(kind).expect("string serialises"));
    for (key, value) in fields {
        out.push(',');
        out.push_str(&serde_json::to_string(key).expect("key serialises"));
        out.push(':');
        let rendered = match value {
            Field::Number(n) if n.is_finite() => format!("{n:.6}"),
            other => serde_json::to_string(&other.to_json_value()).expect("scalar serialises"),
        };
        out.push_str(&rendered);
    }
    out.push('}');
    out
}

/// Convenience helper for serialising arbitrary `serde::Serialize` records into a trace line.
pub fn render_struct<T: serde::Serialize>(kind: &str, payload: &T) -> Result<String, String> {
    let mut map = Map::new();
    map.insert("kind".into(), Value::String(kind.into()));
    match serde_json::to_value(payload).map_err(|e| format!("trace serialise error: {e}"))? {
        Value::Object(fields) => {
            for (k, v) in fields {
                map.insert(k, v);
            }
        }
        other => {
            map.insert("payload".into(), other);
        }
    }
    serde_json::to_string(&Value::Object(map)).map_err(|e| format!("trace serialise error: {e}"))
}

/// Append-only JSONL trace sink (`TraceWriter::none()` discards cleanly).
pub struct TraceWriter {
    sink: Option<BufWriter<File>>,
}

impl TraceWriter {
    pub fn none() -> Self {
        Self { sink: None }
    }

    pub fn create(path: &Path) -> Result<Self, String> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("could not create {}: {e}", parent.display()))?;
        }
        let file =
            File::create(path).map_err(|e| format!("could not open {}: {e}", path.display()))?;
        Ok(Self {
            sink: Some(BufWriter::new(file)),
        })
    }

    pub fn write(&mut self, kind: &str, fields: &[(&str, Field)]) {
        let Some(sink) = self.sink.as_mut() else {
            return;
        };
        let line = render_line(kind, fields);
        if let Err(e) = writeln!(sink, "{line}") {
            eprintln!("trace write failed: {e}");
        }
    }

    pub fn finish(&mut self) {
        if let Some(sink) = self.sink.as_mut()
            && let Err(e) = sink.flush()
        {
            eprintln!("trace flush failed: {e}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn line_is_valid_json_with_kind_first() {
        let line = render_line(
            "step",
            &[
                ("step", count(3)),
                ("step_ms", number(1.5)),
                ("readback", flag(true)),
            ],
        );
        assert_eq!(
            line,
            "{\"kind\":\"step\",\"step\":3,\"step_ms\":1.500000,\"readback\":true}"
        );
        let parsed: Value = serde_json::from_str(&line).unwrap();
        assert_eq!(parsed["kind"], "step");
        assert_eq!(parsed["step"], 3);
        assert_eq!(parsed["readback"], true);
    }

    #[test]
    fn quotes_backslashes_and_control_chars_round_trip_cleanly() {
        let raw = "say \"hi\"\\ok\nnext\u{0007}end";
        let line = render_line("event", &[("detail", text(raw))]);
        assert!(!line.contains('\n'));
        let parsed: Value = serde_json::from_str(&line).unwrap();
        assert_eq!(parsed["detail"], raw);
    }

    #[test]
    fn non_finite_numbers_serialise_as_null() {
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let line = render_line("step", &[("loss", number(bad))]);
            assert_eq!(line, "{\"kind\":\"step\",\"loss\":null}");
            let parsed: Value = serde_json::from_str(&line).unwrap();
            assert!(parsed["loss"].is_null());
        }
    }

    #[test]
    fn file_writer_round_trips_jsonl_lines_to_disk() {
        let path = std::env::temp_dir().join(format!(
            "blaze-trace-writer-test-{}.jsonl",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&path);

        let mut writer = TraceWriter::create(&path).expect("create trace file");
        writer.write(
            "header",
            &[("arch", text("llama_mini")), ("seed", count(42))],
        );
        writer.write(
            "step",
            &[
                ("step", count(1)),
                ("loss", number(2.5)),
                ("ok", flag(true)),
            ],
        );
        writer.finish();

        let content = std::fs::read_to_string(&path).expect("read written jsonl");
        let lines: Vec<Value> = content
            .lines()
            .map(|l| serde_json::from_str(l).expect("valid json line"))
            .collect();
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[0]["kind"], "header");
        assert_eq!(lines[0]["arch"], "llama_mini");
        assert_eq!(lines[1]["kind"], "step");
        assert_eq!(lines[1]["step"], 1);
        assert_eq!(lines[1]["ok"], true);
        let _ = std::fs::remove_file(&path);
    }
}
