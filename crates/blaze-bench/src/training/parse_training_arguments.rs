//! The command line the real training workloads are driven by.
//!
//! # Why flags here when the rest of this crate reads the environment
//!
//! Everything else in `blaze-bench` is configured through `BLAZE_*` variables,
//! and that convention is not being replaced — the existing branches still read
//! the environment exactly as they did. The training mode takes flags because
//! it is the one surface a person drives by hand while reading a trace, and
//! because the same flags have to reach **two different binaries**: this crate
//! and `blaze-baseline`, which is compiled against a different Burn and shares
//! this file by source rather than by dependency.
//!
//! That sharing is the reason this module knows nothing about Burn, about
//! `blaze-core`, or about the planner. It parses strings.
//!
//! # The two run shapes, and why fixed-N is not the protocol one
//!
//! ```text
//!   --steps N            run exactly N steps. Ad-hoc, and what --smoke uses.
//!   --window-seconds S   the measurement protocol: run until the arm's own
//!                        phase-A condition is met (the planner settles, or
//!                        step time stabilises), then measure for S seconds of
//!                        settled training.
//! ```
//!
//! They are mutually exclusive and the parser rejects both together, because a
//! run that silently honoured one and ignored the other would produce a trace
//! whose header disagreed with its own contents.

use std::path::PathBuf;

/// The three real training workloads.
///
/// Each is the trainable counterpart of a cell this project has already
/// measured forward-only, so the fusion categories stay comparable. The
/// mapping is stated here because it is the thing a reader most needs and the
/// thing a later edit is most likely to break.
///
/// ```text
///   cnn        MNIST 28x28          full-fusion category
///   mlp        MNIST flattened      no-fusion category (width 1025)
///   attention  tiny-Shakespeare     intermediate category
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrainingArchitecture {
    Cnn,
    Mlp,
    Attention,
}

impl TrainingArchitecture {
    pub fn parse(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "cnn" | "conv" | "convolutional" => Some(Self::Cnn),
            "mlp" | "mlp1025" | "residual" => Some(Self::Mlp),
            "attention" | "attn" | "lm" => Some(Self::Attention),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Cnn => "cnn",
            Self::Mlp => "mlp",
            Self::Attention => "attention",
        }
    }

    pub fn all() -> [Self; 3] {
        [Self::Cnn, Self::Mlp, Self::Attention]
    }

    /// The dataset this architecture trains on, for the trace and the report.
    pub fn dataset(self) -> &'static str {
        match self {
            Self::Cnn | Self::Mlp => "mnist",
            Self::Attention => "tiny-shakespeare",
        }
    }
}

/// How long the run goes on for.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RunLength {
    /// Exactly this many steps, no phases. Ad-hoc runs and the smoke.
    FixedSteps(usize),
    /// Phase A until the arm's own condition, then this many seconds of
    /// measured steady-state training.
    SettleThenWindow { window_seconds: f64 },
}

#[derive(Debug, Clone)]
pub struct TrainingArguments {
    pub architecture: TrainingArchitecture,
    pub length: RunLength,
    pub trace: Option<PathBuf>,
    /// Which arm this run is, purely as a label. The binary knows whether it is
    /// patched or stock; it cannot know whether stock Burn was configured for
    /// full fusion or none, because that lives in `burn.toml` and is set by the
    /// driver script. So the driver states it and the trace records it.
    pub arm: String,
    pub repeat: usize,
    /// Marks the run as a smoke check in the trace. Smoke numbers are
    /// indicative, and a trace that did not say so would be quoted as a
    /// measurement by the first reader who found it.
    pub smoke: bool,
    pub learning_rate: f64,
    pub seed: u64,
    pub data_dir: PathBuf,
}

/// Steps a `--smoke` run takes unless told otherwise.
///
/// Not five. The brief asked for about five and five cannot answer the question
/// the smoke exists to answer: the first several steps are kernel compilation
/// and autotune, so a five-step mean is a measurement of the compiler. Thirty
/// leaves twenty settled-ish steps to average, still runs in seconds, and is
/// enough for the planner to leave `Discovering` and enter `Warming`, which is
/// one of the declared pass lines.
pub const SMOKE_STEPS: usize = 30;

pub const DEFAULT_WINDOW_SECONDS: f64 = 60.0;

/// Parse a training invocation out of a raw argument list.
///
/// Returns `Ok(None)` when `--train` is absent, which is how both binaries keep
/// their existing environment-driven branches working untouched: no `--train`,
/// no training mode, nothing else observed.
pub fn parse<I>(args: I) -> Result<Option<TrainingArguments>, String>
where
    I: IntoIterator<Item = String>,
{
    let args: Vec<String> = args.into_iter().collect();

    let mut architecture: Option<TrainingArchitecture> = None;
    let mut steps: Option<usize> = None;
    let mut window_seconds: Option<f64> = None;
    let mut trace: Option<PathBuf> = None;
    let mut arm: Option<String> = None;
    let mut repeat: usize = 1;
    let mut smoke = false;
    let mut learning_rate: Option<f64> = None;
    let mut seed: u64 = 0xB1A2E_5EED;
    let mut data_dir: Option<PathBuf> = None;

    // A value-taking flag at the very end of the list is the error this closure
    // exists for. Indexing past the end would panic, and a panic on a typo is a
    // worse experience than a sentence naming the flag.
    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        let value = |i: &mut usize| -> Result<String, String> {
            *i += 1;
            args.get(*i)
                .cloned()
                .ok_or_else(|| format!("{flag} needs a value"))
        };
        match flag {
            "--train" => {
                let name = value(&mut i)?;
                architecture = Some(TrainingArchitecture::parse(&name).ok_or_else(|| {
                    format!(
                        "unknown training architecture {name:?} — expected one of {}",
                        TrainingArchitecture::all()
                            .iter()
                            .map(|a| a.name())
                            .collect::<Vec<_>>()
                            .join(", ")
                    )
                })?);
            }
            "--steps" => {
                let raw = value(&mut i)?;
                let parsed: usize = raw
                    .parse()
                    .map_err(|_| format!("--steps expects a whole number, got {raw:?}"))?;
                if parsed == 0 {
                    return Err("--steps must be at least 1".into());
                }
                steps = Some(parsed);
            }
            "--window-seconds" => {
                let raw = value(&mut i)?;
                let parsed: f64 = raw
                    .parse()
                    .map_err(|_| format!("--window-seconds expects a number, got {raw:?}"))?;
                if !(parsed.is_finite() && parsed > 0.0) {
                    return Err(format!("--window-seconds must be positive, got {raw:?}"));
                }
                window_seconds = Some(parsed);
            }
            "--trace" => trace = Some(PathBuf::from(value(&mut i)?)),
            "--arm" => arm = Some(value(&mut i)?),
            "--repeat" => {
                let raw = value(&mut i)?;
                repeat = raw
                    .parse()
                    .map_err(|_| format!("--repeat expects a whole number, got {raw:?}"))?;
            }
            "--lr" => {
                let raw = value(&mut i)?;
                let parsed: f64 = raw
                    .parse()
                    .map_err(|_| format!("--lr expects a number, got {raw:?}"))?;
                if !(parsed.is_finite() && parsed > 0.0) {
                    return Err(format!("--lr must be positive, got {raw:?}"));
                }
                learning_rate = Some(parsed);
            }
            "--seed" => {
                let raw = value(&mut i)?;
                seed = raw
                    .parse()
                    .map_err(|_| format!("--seed expects a whole number, got {raw:?}"))?;
            }
            "--data-dir" => data_dir = Some(PathBuf::from(value(&mut i)?)),
            "--smoke" => smoke = true,
            // Unknown arguments are ignored rather than rejected. Both binaries
            // are also driven by the environment and are launched by scripts
            // that pass their own things; rejecting the unrecognised would make
            // this parser refuse invocations that have nothing to do with it.
            _ => {}
        }
        i += 1;
    }

    let Some(architecture) = architecture else {
        return Ok(None);
    };

    if steps.is_some() && window_seconds.is_some() {
        return Err(
            "--steps and --window-seconds are two different run shapes; pass one, not both".into(),
        );
    }

    let length = match (steps, window_seconds, smoke) {
        (Some(n), _, _) => RunLength::FixedSteps(n),
        (None, Some(s), _) => RunLength::SettleThenWindow { window_seconds: s },
        (None, None, true) => RunLength::FixedSteps(SMOKE_STEPS),
        (None, None, false) => RunLength::SettleThenWindow {
            window_seconds: DEFAULT_WINDOW_SECONDS,
        },
    };

    Ok(Some(TrainingArguments {
        architecture,
        length,
        trace,
        arm: arm.unwrap_or_else(|| "unlabelled".into()),
        repeat,
        smoke,
        // 1e-4 rather than a larger value because the point is a real gradient
        // step whose loss visibly falls, on three networks of very different
        // depth, without any per-architecture tuning. A rate that diverges on
        // one of them would turn a measurement rig into a debugging session.
        learning_rate: learning_rate.unwrap_or(1e-4),
        seed,
        data_dir: data_dir.unwrap_or_else(|| PathBuf::from("data")),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn no_train_flag_means_this_module_is_not_involved() {
        assert!(parse(args(&[])).unwrap().is_none());
        // The environment-driven branches pass their own arguments, and this
        // parser must stay out of their way rather than rejecting them.
        assert!(parse(args(&["--steps", "40", "--quiet"])).unwrap().is_none());
    }

    #[test]
    fn an_unknown_architecture_names_what_was_expected() {
        let error = parse(args(&["--train", "resnet"])).unwrap_err();
        assert!(error.contains("resnet"), "{error}");
        assert!(error.contains("attention"), "{error}");
    }

    #[test]
    fn a_flag_with_no_value_reports_the_flag_rather_than_panicking() {
        // The whole list ending on a value-taking flag is the index-past-the-end
        // case, and it arrives from a shell typo rather than from a program.
        for flag in ["--train", "--steps", "--trace", "--window-seconds", "--arm"] {
            let error = parse(args(&[flag])).unwrap_err();
            assert!(error.contains(flag), "{flag}: {error}");
        }
    }

    #[test]
    fn the_two_run_shapes_cannot_both_be_asked_for() {
        let error = parse(args(&[
            "--train",
            "cnn",
            "--steps",
            "100",
            "--window-seconds",
            "60",
        ]))
        .unwrap_err();
        assert!(error.contains("run shapes"), "{error}");
    }

    #[test]
    fn smoke_takes_a_fixed_step_count_and_the_protocol_takes_a_window() {
        let smoke = parse(args(&["--train", "cnn", "--smoke"]))
            .unwrap()
            .unwrap();
        assert_eq!(smoke.length, RunLength::FixedSteps(SMOKE_STEPS));
        assert!(smoke.smoke);

        let protocol = parse(args(&["--train", "cnn"])).unwrap().unwrap();
        assert_eq!(
            protocol.length,
            RunLength::SettleThenWindow {
                window_seconds: DEFAULT_WINDOW_SECONDS
            }
        );
        assert!(!protocol.smoke);
    }

    #[test]
    fn an_explicit_step_count_beats_smokes_default() {
        // --smoke is a label as well as a length. Passing both must keep the
        // label and honour the count, not silently reset to thirty.
        let parsed = parse(args(&["--train", "mlp", "--smoke", "--steps", "7"]))
            .unwrap()
            .unwrap();
        assert_eq!(parsed.length, RunLength::FixedSteps(7));
        assert!(parsed.smoke);
    }

    #[test]
    fn degenerate_numbers_are_refused_rather_than_run() {
        // Zero steps is a run that proves nothing while exiting successfully,
        // which is worse than an error.
        assert!(parse(args(&["--train", "cnn", "--steps", "0"])).is_err());
        assert!(parse(args(&["--train", "cnn", "--window-seconds", "0"])).is_err());
        assert!(parse(args(&["--train", "cnn", "--window-seconds", "-3"])).is_err());
        assert!(parse(args(&["--train", "cnn", "--steps", "many"])).is_err());
        assert!(parse(args(&["--train", "cnn", "--lr", "0"])).is_err());
    }

    #[test]
    fn the_last_occurrence_of_a_repeated_flag_wins() {
        // Scripts build argument lists by appending, so a repeat is a real
        // input rather than a malformed one.
        let parsed = parse(args(&["--train", "cnn", "--train", "attention"]))
            .unwrap()
            .unwrap();
        assert_eq!(parsed.architecture, TrainingArchitecture::Attention);
    }

    #[test]
    fn architecture_aliases_resolve_and_are_case_insensitive() {
        assert_eq!(
            TrainingArchitecture::parse("ATTN"),
            Some(TrainingArchitecture::Attention)
        );
        assert_eq!(
            TrainingArchitecture::parse(" mlp1025 "),
            Some(TrainingArchitecture::Mlp)
        );
        assert_eq!(TrainingArchitecture::parse(""), None);
    }

    #[test]
    fn every_architecture_is_reachable_by_its_own_canonical_name() {
        // Guards the enum against gaining a variant whose name does not parse
        // back — the failure would only show as a script silently running the
        // wrong network.
        for a in TrainingArchitecture::all() {
            assert_eq!(TrainingArchitecture::parse(a.name()), Some(a));
        }
    }
}
