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

/// The ten real training workloads.
///
/// The founding three are each the trainable counterpart of a cell this project
/// has already measured forward-only, so the fusion categories stay comparable.
/// The mapping is stated here because it is the thing a reader most needs and
/// the thing a later edit is most likely to break.
///
/// ```text
///   cnn          MNIST 28x28        full-fusion category
///   mlp          MNIST flattened    no-fusion category (width 1025)
///   attention    tiny-Shakespeare   intermediate category
/// ```
///
/// # The no-fusion hunt, added 2026-08-25
///
/// All three of the above kept Burn's own plan under training, so the owner's
/// contingency rule fires: replace and keep hunting until one-per-class holds
/// **in the training regime**. These three are genuinely different
/// architectures rather than further shape variants, each reproducing a graph
/// the bench already measured forward-only, at the shape it was measured at:
///
/// ```text
///   contrastive  MNIST classifier   forward NONE at 1.9x — the one no-fusion
///                                   CLASSIFICATION row never trained
///   gemm         MNIST classifier   forward UNCLASSIFIABLE — a pure matmul
///                                   chain, so the least for fusers to weld
///   moe          MNIST classifier   forward INTERMEDIATE at -11.35%, the
///                                   largest interior margin held
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrainingArchitecture {
    Cnn,
    Mlp,
    Attention,
    Contrastive,
    Gemm,
    Moe,
    // ------------------------------------------- the production round, 2026-08-25
    //
    // The owner's direction: the architectures so far are not how real networks
    // are trained. These four are real architectures with real trainer features
    // — dropout, label smoothing, AdamW with weight decay, learning-rate
    // schedules, batch normalisation — kept deliberately light, at MNIST and
    // tiny-Shakespeare scale rather than ImageNet.
    //
    // They are not shape variants of anything. Each poses an execution shape
    // the repertoire does not already have.
    GptMini,
    ResnetMini,
    LstmChar,
    Autoencoder,
}

impl TrainingArchitecture {
    pub fn parse(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "cnn" | "conv" | "convolutional" => Some(Self::Cnn),
            "mlp" | "mlp1025" | "residual" => Some(Self::Mlp),
            "attention" | "attn" | "lm" => Some(Self::Attention),
            "contrastive" | "contr" | "similarity" => Some(Self::Contrastive),
            "gemm" | "tower" | "gemm_epilogue" => Some(Self::Gemm),
            "moe" | "mixture" | "moe_gate" => Some(Self::Moe),
            "gpt" | "gpt_mini" | "gpt-mini" | "transformer" => Some(Self::GptMini),
            "resnet" | "resnet_mini" | "resnet-mini" => Some(Self::ResnetMini),
            "lstm" | "lstm_char" | "lstm-char" | "rnn" => Some(Self::LstmChar),
            "autoencoder" | "ae" | "autoenc" => Some(Self::Autoencoder),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Cnn => "cnn",
            Self::Mlp => "mlp",
            Self::Attention => "attention",
            Self::Contrastive => "contrastive",
            Self::Gemm => "gemm",
            Self::Moe => "moe",
            Self::GptMini => "gpt_mini",
            Self::ResnetMini => "resnet_mini",
            Self::LstmChar => "lstm_char",
            Self::Autoencoder => "autoencoder",
        }
    }

    pub fn all() -> [Self; 10] {
        [
            Self::Cnn,
            Self::Mlp,
            Self::Attention,
            Self::Contrastive,
            Self::Gemm,
            Self::Moe,
            Self::GptMini,
            Self::ResnetMini,
            Self::LstmChar,
            Self::Autoencoder,
        ]
    }

    /// Whether this workload's objective is reconstruction rather than
    /// classification.
    ///
    /// The autoencoder has no class head and no softmax, so "accuracy" is
    /// meaningless for it and the trace reports reconstruction error instead.
    /// Reported as a property rather than inferred from a zero accuracy, which
    /// is what a broken classifier also looks like.
    pub fn is_reconstruction(self) -> bool {
        matches!(self, Self::Autoencoder)
    }

    /// The dataset this architecture trains on, for the trace and the report.
    pub fn dataset(self) -> &'static str {
        // Exhaustive on purpose, with no catch-all arm. A `_ => "mnist"`
        // would compile forever and silently mislabel the next architecture
        // that trains on something else; this way the compiler asks.
        match self {
            // The character corpus: two language models, one transformer and
            // one recurrent.
            Self::Attention | Self::GptMini | Self::LstmChar => "tiny-shakespeare",
            // Every other body is `[batch, width] -> [batch, width]`, so an
            // MNIST classifier wraps it in exactly two matmuls — an input
            // embedding and a linear head — around a body of tens of GFLOPs.
            // The autoencoder is the exception that proves it: same dataset,
            // no head at all, because its target IS its input.
            Self::Cnn
            | Self::Mlp
            | Self::Contrastive
            | Self::Gemm
            | Self::Moe
            | Self::ResnetMini
            | Self::Autoencoder => "mnist",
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
    /// `None` when `--lr` was not passed, so each architecture can supply its
    /// own default without the workload having to guess whether an incoming
    /// 1e-4 was chosen or inherited.
    ///
    /// It used to be an `f64` defaulted here and then floored per architecture
    /// with `.max()`. That made `--lr` a value the run could silently raise —
    /// `--lr 0.00001` on `resnet_mini` ran at 2e-2, two thousand times higher,
    /// while the trace header recorded the number the caller typed. A flag that
    /// is overridden without saying so is worse than one that does not exist.
    pub learning_rate: Option<f64>,
    pub seed: u64,
    pub data_dir: PathBuf,
    /// Hidden width of the residual MLP. `None` keeps the default 1025.
    ///
    /// Exposed because the evidence matrix already swept this axis
    /// forward-only, and the owner's contingency rule requires re-screening a
    /// workload's class **in the training regime** when it lands outside its
    /// predicted one. `mlp@2049` and `mlp@1024` are the screen candidates; they
    /// must run through this same training workload rather than a second one,
    /// or the comparison is against a different program.
    pub hidden_width: Option<usize>,
    /// Model dimension of the attention language model. `None` keeps 256.
    ///
    /// Same reasoning; `attn@257` and `attn@384` are the screen candidates.
    /// Note that 384 is divisible by 128 and still refused fusion forward-only,
    /// which is why this axis is not the alignment axis and has to be swept
    /// separately from the MLP's.
    pub model_dim: Option<usize>,
    /// Expert count for the mixture-of-experts. `None` keeps the measured 4.
    ///
    /// The one axis the bench swept on these three: E=2, 4 and 8 all classify
    /// intermediate, at −6.87%, −9.69% and −11.43%, with the winning cut set
    /// invariant across them. Cheap to expose because the mixture is dense —
    /// every expert sees every sample — so cost scales linearly in E and
    /// nothing else about the topology moves.
    pub experts: Option<usize>,
    /// A forced merge-veto mask, applied at startup with the planner off.
    ///
    /// **Reaches stream positions 0–63 only, and that is a hard limit in the
    /// patch** — `should_veto_merge` tests `boundary < 64` before consulting
    /// the mask at all. Under a backward pass this is a minority of the space:
    /// attention accepts merges out to boundary 197, half of them at 64 or
    /// above. A mask sweep that finds nothing is therefore indistinguishable
    /// from a winning cut sitting above the ceiling, which is precisely the
    /// question a headroom separator exists to answer.
    ///
    /// Kept because it is the cheapest way to force a small, low-numbered
    /// partition, and because a `u64` is a convenient shape for a sweep. Use
    /// [`TrainingArguments::veto_boundaries`] for anything that has to be able
    /// to reach the whole graph.
    pub veto_mask: Option<u64>,
    /// Forced merge-veto by explicit boundary position, with **no ceiling**.
    ///
    /// The instrument the mask should have been. The patch carries a
    /// boundary-list control alongside the bitmask — added when the stride
    /// veto failed, precisely because the mask "would look thorough and
    /// explore a few percent of the space" — and it is bounded by nothing.
    ///
    /// It is reachable only through `BLAZE_VETO_BOUNDARIES`, so this flag sets
    /// that variable before any fusion happens rather than calling a setter
    /// that does not exist. See `apply_forced_controls_to_environment`.
    pub veto_boundaries: Option<Vec<u64>>,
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
    let mut hidden_width: Option<usize> = None;
    let mut model_dim: Option<usize> = None;
    let mut experts: Option<usize> = None;
    let mut veto_mask: Option<u64> = None;
    let mut veto_boundaries: Option<Vec<u64>> = None;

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
            "--width" => hidden_width = Some(positive(&value(&mut i)?, "--width")?),
            "--dim" => model_dim = Some(positive(&value(&mut i)?, "--dim")?),
            "--experts" => experts = Some(positive(&value(&mut i)?, "--experts")?),
            "--veto-boundaries" => {
                let raw = value(&mut i)?;
                let mut list = Vec::new();
                for part in raw.split(',') {
                    let part = part.trim();
                    if part.is_empty() {
                        continue;
                    }
                    list.push(part.parse::<u64>().map_err(|_| {
                        format!(
                            "--veto-boundaries expects comma-separated whole numbers, \
                             and {part:?} is not one"
                        )
                    })?);
                }
                if list.is_empty() {
                    return Err(
                        "--veto-boundaries was given no boundaries; omit the flag to veto \
                         nothing"
                            .into(),
                    );
                }
                veto_boundaries = Some(list);
            }
            "--veto-mask" => {
                let raw = value(&mut i)?;
                // Hex as well as decimal. A mask is a set of bit positions and
                // is far easier to read as hex, and a driver script that
                // computed one with printf '%#x' would otherwise be rejected.
                let parsed = match raw.strip_prefix("0x").or_else(|| raw.strip_prefix("0X")) {
                    Some(hex) => u64::from_str_radix(hex, 16),
                    None => raw.parse::<u64>(),
                };
                veto_mask = Some(parsed.map_err(|_| {
                    format!("--veto-mask expects a u64, decimal or 0x-prefixed, got {raw:?}")
                })?);
            }
            "--smoke" => smoke = true,
            // Without this, `--help` falls into the ignore-unknown arm and, if
            // `--train` was also given, silently starts a sixty-second training
            // run. A driver script or a person asking what the flags are should
            // not get a measurement.
            "--help" | "-h" => return Err(usage()),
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

    // A shape parameter the chosen architecture does not use is refused rather
    // than ignored. Ignoring it produces a run whose trace says `mlp@1025`
    // while the command line said 2049, and the only reader who ever notices is
    // one trying to explain a result that was never measured.
    // The hint names the sibling flag only where that flag would actually be
    // accepted. Suggesting `--dim` to someone running `cnn` earns them a second
    // exit 2, because the CNN has neither a hidden width nor a model dimension —
    // its shape axis is channels, which no flag exposes.
    let sibling = |wanted: TrainingArchitecture, flag: &str| -> String {
        if architecture == wanted {
            format!(" — did you mean {flag}?")
        } else {
            // Written for the CNN, and wrong for everything else it now
            // reaches: a transformer has no channel count. The honest general
            // statement is that this architecture's shape is fixed, which is
            // true of every one that refuses both flags.
            format!(
                " — {}'s shape is fixed at the cell it was measured at, and none of \
                 its dimensions is exposed as a flag",
                architecture.name()
            )
        }
    };
    if hidden_width.is_some() && architecture != TrainingArchitecture::Mlp {
        return Err(format!(
            "--width is the residual MLP's hidden width and {} does not have one{}",
            architecture.name(),
            sibling(TrainingArchitecture::Attention, "--dim")
        ));
    }
    if model_dim.is_some() && architecture != TrainingArchitecture::Attention {
        return Err(format!(
            "--dim is the attention model's dimension and {} does not have one{}",
            architecture.name(),
            sibling(TrainingArchitecture::Mlp, "--width")
        ));
    }
    if experts.is_some() && architecture != TrainingArchitecture::Moe {
        return Err(format!(
            "--experts is the mixture-of-experts' branch count and {} has no experts",
            architecture.name()
        ));
    }

    // Both forced controls at once is refused rather than OR-ed. The patch
    // does OR them, so it would run — but the resulting partition is the union
    // of two differently-shaped instructions, and no reader of the trace could
    // reconstruct which control produced which cut. A forced plan whose
    // provenance is ambiguous is exactly the kind of number this project has
    // had to throw away before.
    if veto_mask.is_some() && veto_boundaries.is_some() {
        return Err(
            "--veto-mask and --veto-boundaries are two ways of naming the same thing and \
             the patch OR-s them, so the resulting plan could not be attributed to either. \
             Pass one."
                .into(),
        );
    }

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
        // Passed through as an Option. The per-architecture default lives in
        // `build_trainable_workloads::default_learning_rate`, next to the
        // schedule that consumes it.
        learning_rate,
        seed,
        data_dir: data_dir.unwrap_or_else(|| PathBuf::from("data")),
        hidden_width,
        model_dim,
        experts,
        veto_mask,
        veto_boundaries,
    }))
}

/// The flag surface, as a string, so `--help` and an error can share it.
pub fn usage() -> String {
    "\
usage: <binary> --train <ARCH> [options]

  ARCH is one of:
    cnn mlp attention              the founding set, one per forward class
    contrastive gemm moe           the no-fusion hunt
    gpt_mini resnet_mini           the production round: real architectures
    lstm_char autoencoder          with real trainer features

  --steps N              run exactly N steps (what --smoke uses)
  --window-seconds S     settle, then measure for S seconds. Mutually
                         exclusive with --steps
  --smoke                a short run, labelled as such in the trace, with the
                         probe determinism check at the end
  --trace PATH           write the JSON Lines trace here
  --arm LABEL            the arm's name, for the trace. The stock binary cannot
                         know whether burn.toml says full or none, so the
                         driver states it
  --repeat R             repeat index, for the trace
  --lr F                 learning rate (default 1e-4)
  --seed N               seed for the batch sampler; both arms must match
  --data-dir PATH        where tinyshakespeare.txt lives (default `data`)

shape, for the class screen — defaults are the measured cells and are never
moved by omitting these:
  --width N              the residual MLP's hidden width (default 1025)
  --dim N                the attention model's dimension (default 256)
  --experts N            the mixture-of-experts' branch count (default 4).
                         The bench swept E=2/4/8; all three classify
                         intermediate and the winning cut set is invariant

forced plans, patched binary only, planner off. Pass one, not both:
  --veto-boundaries L    comma-separated stream positions to refuse merges at.
                         NO position ceiling — the instrument to prefer
  --veto-mask N          a u64 bitmask, decimal or 0x. Reaches positions 0-63
                         ONLY; training graphs discover boundaries well past
                         that, so a mask that finds nothing may simply not
                         reach the winner
"
    .into()
}

/// Parse a shape parameter, refusing zero.
///
/// A zero width or dimension is not a smaller network, it is a network with no
/// hidden layer at all — which reaches Burn as a zero-sized tensor and fails a
/// long way from the flag that caused it.
fn positive(raw: &str, flag: &str) -> Result<usize, String> {
    let parsed: usize = raw
        .parse()
        .map_err(|_| format!("{flag} expects a whole number, got {raw:?}"))?;
    if parsed == 0 {
        return Err(format!("{flag} must be at least 1"));
    }
    Ok(parsed)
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
        // The example used to be "resnet", which the production round then
        // turned into a real alias — so this test began asserting that a valid
        // architecture was rejected. A name chosen for being *architecturally*
        // implausible rather than merely absent today is what keeps it honest.
        let error = parse(args(&["--train", "not-an-architecture"])).unwrap_err();
        assert!(error.contains("not-an-architecture"), "{error}");
        // The message lists the canonical set, so it must name both ends of it.
        assert!(error.contains("attention"), "{error}");
        assert!(error.contains("autoencoder"), "{error}");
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
    fn the_learning_rate_is_absent_until_asked_for() {
        // The distinction the Option exists to preserve: a workload must be
        // able to tell "the caller chose 1e-4" from "nobody said". Without it
        // the architecture default has to be applied as a floor, and a floor
        // silently raises a rate the caller deliberately lowered.
        assert_eq!(
            parse(args(&["--train", "resnet_mini"]))
                .unwrap()
                .unwrap()
                .learning_rate,
            None
        );
        assert_eq!(
            parse(args(&["--train", "resnet_mini", "--lr", "0.00001"]))
                .unwrap()
                .unwrap()
                .learning_rate,
            Some(1.0e-5)
        );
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
    fn a_shape_parameter_the_architecture_does_not_have_is_refused() {
        // Silently ignoring it is the failure mode: the trace would say the
        // default shape while the command line said something else, and the
        // only reader who notices is one explaining a result never measured.
        let error = parse(args(&["--train", "cnn", "--width", "2049"])).unwrap_err();
        assert!(error.contains("--width"), "{error}");
        assert!(error.contains("cnn"), "{error}");

        let error = parse(args(&["--train", "mlp", "--dim", "384"])).unwrap_err();
        assert!(error.contains("--dim"), "{error}");

        // …and each is accepted on the architecture that does have it.
        assert_eq!(
            parse(args(&["--train", "mlp", "--width", "2049"]))
                .unwrap()
                .unwrap()
                .hidden_width,
            Some(2049)
        );
        assert_eq!(
            parse(args(&["--train", "attention", "--dim", "384"]))
                .unwrap()
                .unwrap()
                .model_dim,
            Some(384)
        );
    }

    #[test]
    fn the_default_shapes_are_untouched_when_nothing_is_passed() {
        // The screen candidates must not become the defaults by accident: the
        // measured cells are mlp@1025 and attention@256, and `None` here is
        // what preserves them.
        for name in ["cnn", "mlp", "attention"] {
            let parsed = parse(args(&["--train", name])).unwrap().unwrap();
            assert_eq!(parsed.hidden_width, None, "{name}");
            assert_eq!(parsed.model_dim, None, "{name}");
            assert_eq!(parsed.veto_mask, None, "{name}");
        }
    }

    #[test]
    fn a_zero_shape_is_refused_because_it_is_not_a_smaller_network() {
        // Zero reaches Burn as a zero-sized tensor and fails a long way from
        // the flag that caused it.
        assert!(parse(args(&["--train", "mlp", "--width", "0"])).is_err());
        assert!(parse(args(&["--train", "attention", "--dim", "0"])).is_err());
        assert!(parse(args(&["--train", "mlp", "--width", "wide"])).is_err());
    }

    #[test]
    fn a_veto_mask_reads_decimal_and_hex_alike() {
        let decimal = parse(args(&["--train", "attention", "--veto-mask", "48"]))
            .unwrap()
            .unwrap();
        let hex = parse(args(&["--train", "attention", "--veto-mask", "0x30"]))
            .unwrap()
            .unwrap();
        assert_eq!(decimal.veto_mask, Some(48));
        assert_eq!(hex.veto_mask, decimal.veto_mask);

        // Zero is a legal mask — it means "veto nothing", which is the
        // reference plan and a genuine thing to force deliberately.
        assert_eq!(
            parse(args(&["--train", "cnn", "--veto-mask", "0"]))
                .unwrap()
                .unwrap()
                .veto_mask,
            Some(0)
        );
        assert!(parse(args(&["--train", "cnn", "--veto-mask", "0xZZ"])).is_err());
    }

    #[test]
    fn boundaries_parse_as_a_list_and_are_not_capped_at_63() {
        // The whole reason this flag exists beside --veto-mask: the mask is
        // bounded at position 63 by the patch, and a training graph's
        // boundaries run well past it — attention reaches 197.
        let parsed = parse(args(&["--train", "attention", "--veto-boundaries", "99,103,197"]))
            .unwrap()
            .unwrap();
        assert_eq!(parsed.veto_boundaries, Some(vec![99, 103, 197]));

        // Whitespace and a trailing comma are what a shell-built list actually
        // looks like.
        let parsed = parse(args(&["--train", "attention", "--veto-boundaries", " 4, 8, "]))
            .unwrap()
            .unwrap();
        assert_eq!(parsed.veto_boundaries, Some(vec![4, 8]));
    }

    #[test]
    fn a_boundary_list_that_names_nothing_is_refused() {
        // An empty list silently means "veto nothing", which is the reference
        // plan wearing the costume of a forced one.
        assert!(parse(args(&["--train", "cnn", "--veto-boundaries", ""])).is_err());
        assert!(parse(args(&["--train", "cnn", "--veto-boundaries", " , "])).is_err());
        assert!(parse(args(&["--train", "cnn", "--veto-boundaries", "4,x"])).is_err());
    }

    #[test]
    fn the_two_forced_controls_cannot_both_be_given() {
        // The patch OR-s them, so it would run and produce a partition nobody
        // could attribute to either control.
        let error = parse(args(&[
            "--train", "cnn", "--veto-mask", "0x3", "--veto-boundaries", "99",
        ]))
        .unwrap_err();
        assert!(error.contains("Pass one"), "{error}");
    }

    #[test]
    fn the_no_fusion_hunt_architectures_parse_and_carry_their_datasets() {
        for (name, expected) in [
            ("contrastive", TrainingArchitecture::Contrastive),
            ("contr", TrainingArchitecture::Contrastive),
            ("gemm", TrainingArchitecture::Gemm),
            ("tower", TrainingArchitecture::Gemm),
            ("moe", TrainingArchitecture::Moe),
            ("mixture", TrainingArchitecture::Moe),
        ] {
            assert_eq!(TrainingArchitecture::parse(name), Some(expected), "{name}");
            // All three wrap a two-dimensional body as an MNIST classifier.
            // The mixture was offered a char-LM and does not take it: folding
            // [batch, seq, width] down to [batch * seq, width] would run the
            // body at batch 2048 and stop being the measured cell.
            assert_eq!(expected.dataset(), "mnist", "{name}");
        }
    }

    #[test]
    fn expert_count_belongs_to_the_mixture_and_nothing_else() {
        assert_eq!(
            parse(args(&["--train", "moe", "--experts", "8"]))
                .unwrap()
                .unwrap()
                .experts,
            Some(8)
        );
        // Omitting it keeps the measured cell, E=4.
        assert_eq!(
            parse(args(&["--train", "moe"])).unwrap().unwrap().experts,
            None
        );
        for other in ["cnn", "mlp", "attention", "contrastive", "gemm"] {
            let error = parse(args(&["--train", other, "--experts", "8"])).unwrap_err();
            assert!(error.contains("--experts"), "{other}: {error}");
            assert!(error.contains(other), "{other}: {error}");
        }
        assert!(parse(args(&["--train", "moe", "--experts", "0"])).is_err());
    }

    #[test]
    fn the_shape_flags_stay_pinned_to_their_own_architectures() {
        // The three new bodies are fixed at their measured cells, so neither
        // --width nor --dim applies to them. Silently ignoring one would give a
        // trace naming a shape that was never built.
        for arch in ["contrastive", "gemm", "moe"] {
            assert!(parse(args(&["--train", arch, "--width", "512"])).is_err(), "{arch}");
            assert!(parse(args(&["--train", arch, "--dim", "512"])).is_err(), "{arch}");
        }
    }

    #[test]
    fn the_production_round_architectures_parse_and_route_to_the_right_corpus() {
        for (name, expected, dataset) in [
            ("gpt_mini", TrainingArchitecture::GptMini, "tiny-shakespeare"),
            ("transformer", TrainingArchitecture::GptMini, "tiny-shakespeare"),
            ("lstm_char", TrainingArchitecture::LstmChar, "tiny-shakespeare"),
            ("rnn", TrainingArchitecture::LstmChar, "tiny-shakespeare"),
            ("resnet_mini", TrainingArchitecture::ResnetMini, "mnist"),
            ("autoencoder", TrainingArchitecture::Autoencoder, "mnist"),
            ("ae", TrainingArchitecture::Autoencoder, "mnist"),
        ] {
            assert_eq!(TrainingArchitecture::parse(name), Some(expected), "{name}");
            assert_eq!(expected.dataset(), dataset, "{name}");
        }
    }

    #[test]
    fn only_the_autoencoder_is_a_reconstruction_objective() {
        // Reported as a property rather than inferred from a zero accuracy,
        // because a broken classifier looks exactly like a zero accuracy too.
        for a in TrainingArchitecture::all() {
            assert_eq!(
                a.is_reconstruction(),
                a == TrainingArchitecture::Autoencoder,
                "{}",
                a.name()
            );
        }
    }

    #[test]
    fn the_production_round_exposes_no_shape_flags() {
        // All four are pinned. A shape flag silently ignored would give a trace
        // naming a network that was never built.
        for arch in ["gpt_mini", "resnet_mini", "lstm_char", "autoencoder"] {
            for flag in ["--width", "--dim", "--experts"] {
                assert!(
                    parse(args(&["--train", arch, flag, "128"])).is_err(),
                    "{arch} {flag}"
                );
            }
        }
    }

    #[test]
    fn help_returns_the_flag_surface_instead_of_starting_a_run() {
        // Without this, `--help` falls into the ignore-unknown arm and, with
        // `--train` also present, silently begins a sixty-second measurement.
        for flag in ["--help", "-h"] {
            let error = parse(args(&["--train", "cnn", flag])).unwrap_err();
            assert!(error.contains("--veto-boundaries"), "{flag}: {error}");
            assert!(error.contains("--window-seconds"), "{flag}: {error}");
            // The ceiling belongs in the help text, since the help is where a
            // reader decides which of the two forced controls to reach for.
            assert!(error.contains("0-63"), "{flag}: {error}");
        }
    }

    #[test]
    fn the_hint_does_not_send_a_cnn_user_to_a_flag_cnn_also_refuses() {
        // Following "did you mean --dim?" on cnn earns a second exit 2.
        // Asserts the PROPERTY — no misdirection to a flag this architecture
        // also refuses — rather than the wording. Pinning the phrasing is what
        // made this test fail when the phrasing was corrected: the old text
        // told a transformer user about its "channel count", which a
        // transformer does not have.
        let error = parse(args(&["--train", "cnn", "--width", "2049"])).unwrap_err();
        assert!(!error.contains("did you mean"), "{error}");
        assert!(error.contains("cnn"), "{error}");

        // And the same for an architecture the hint reaches only since the
        // production round, where the old wording was actively wrong.
        let error = parse(args(&["--train", "gpt_mini", "--width", "2049"])).unwrap_err();
        assert!(!error.contains("did you mean"), "{error}");
        assert!(!error.contains("channel"), "{error}");

        // …but on the architecture that does have the sibling, the hint stays.
        let error = parse(args(&["--train", "attention", "--width", "2049"])).unwrap_err();
        assert!(error.contains("did you mean --dim?"), "{error}");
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
