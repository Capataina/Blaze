//! Declarative `clap` CLI arguments and validation shared by `blaze-bench`
//! and `blaze-baseline` for real training runs.

use clap::Args;
use std::path::PathBuf;

/// Steps a `--smoke` run takes unless `--steps` or `--window-seconds` overrides it.
pub const SMOKE_STEPS: usize = 30;

/// Default Phase B steady-state measurement window when neither `--steps` nor
/// `--window-seconds` is passed.
pub const DEFAULT_WINDOW_SECONDS: f64 = 60.0;

/// Default deterministic batch-sampler seed shared by both arms.
pub const DEFAULT_SEED: u64 = 0x000B_1A2E_5EED;

/// The twelve trainable real-world architectures.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrainingArchitecture {
    Cnn,
    Mlp,
    Attention,
    Contrastive,
    Gemm,
    Moe,
    GptMini,
    ResnetMini,
    LstmChar,
    Autoencoder,
    LlamaMini,
    UnetTiny,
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
            "llama" | "llama_mini" | "llama-mini" => Some(Self::LlamaMini),
            "unet" | "unet_tiny" | "unet-tiny" => Some(Self::UnetTiny),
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
            Self::LlamaMini => "llama_mini",
            Self::UnetTiny => "unet_tiny",
        }
    }

    pub fn all() -> [Self; 12] {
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
            Self::LlamaMini,
            Self::UnetTiny,
        ]
    }

    pub fn is_reconstruction(self) -> bool {
        matches!(self, Self::Autoencoder | Self::UnetTiny)
    }

    pub fn dataset(self) -> &'static str {
        match self {
            Self::Attention | Self::GptMini | Self::LstmChar | Self::LlamaMini => {
                "tiny-shakespeare"
            }
            Self::Cnn
            | Self::Mlp
            | Self::Contrastive
            | Self::Gemm
            | Self::Moe
            | Self::ResnetMini
            | Self::Autoencoder
            | Self::UnetTiny => "mnist",
        }
    }
}

/// How long a training run executes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RunLength {
    FixedSteps(usize),
    SettleThenWindow { window_seconds: f64 },
}

/// Raw `clap` flags for training runs (used both by the `train` subcommand and
/// by legacy `--train <ARCH>` invocations from existing scripts).
#[derive(Debug, Clone, Args)]
pub struct TrainingCliArgs {
    /// Architecture to train (cnn, mlp, attention, contrastive, gemm, moe, gpt_mini, resnet_mini, lstm_char, autoencoder).
    #[arg(value_name = "ARCH")]
    pub architecture: String,

    /// Run exactly N training steps (mutually exclusive with --window-seconds).
    #[arg(long, conflicts_with = "window_seconds")]
    pub steps: Option<usize>,

    /// Settle Phase A, then measure steady-state training for S seconds.
    #[arg(long, conflicts_with = "steps")]
    pub window_seconds: Option<f64>,

    /// Write a JSON Lines trace to this file.
    #[arg(long)]
    pub trace: Option<PathBuf>,

    /// Arm label recorded verbatim in the trace (e.g. stock_full, stock_none, blaze_adaptive).
    #[arg(long, default_value = "unlabelled")]
    pub arm: String,

    /// Repeat index recorded in the trace.
    #[arg(long, default_value_t = 1)]
    pub repeat: usize,

    /// Short smoke run with end-of-run probe determinism verification.
    #[arg(long)]
    pub smoke: bool,

    /// Explicit learning rate override (defaults to each architecture's tuned rate).
    #[arg(long = "lr")]
    pub learning_rate: Option<f64>,

    /// Deterministic seed for the batch sampler.
    #[arg(long, default_value_t = DEFAULT_SEED)]
    pub seed: u64,

    /// Directory containing tinyshakespeare.txt.
    #[arg(long, default_value = "data")]
    pub data_dir: PathBuf,

    /// Hidden width override for `mlp` (default 1025).
    #[arg(long)]
    pub width: Option<usize>,

    /// Model dimension override for `attention` (default 256).
    #[arg(long)]
    pub dim: Option<usize>,

    /// Expert branch count override for `moe` (default 4).
    #[arg(long)]
    pub experts: Option<usize>,

    /// Forced merge-veto bitmask (decimal or 0x-prefixed hex; patched binary only, positions 0–63).
    #[arg(long, conflicts_with = "veto_boundaries")]
    pub veto_mask: Option<String>,

    /// Comma-separated stream positions to refuse merges at (patched binary only, no ceiling).
    #[arg(long, conflicts_with = "veto_mask")]
    pub veto_boundaries: Option<String>,
}

/// Validated, strongly typed training arguments consumed by the training runner.
#[derive(Debug, Clone)]
pub struct TrainingArguments {
    pub architecture: TrainingArchitecture,
    pub length: RunLength,
    pub trace: Option<PathBuf>,
    pub arm: String,
    pub repeat: usize,
    pub smoke: bool,
    pub learning_rate: Option<f64>,
    pub seed: u64,
    pub data_dir: PathBuf,
    pub hidden_width: Option<usize>,
    pub model_dim: Option<usize>,
    pub experts: Option<usize>,
    pub veto_mask: Option<u64>,
    pub veto_boundaries: Option<Vec<u64>>,
}

impl TrainingCliArgs {
    /// Validate cross-flag constraints and convert into [`TrainingArguments`].
    pub fn into_validated(self) -> Result<TrainingArguments, String> {
        let architecture = TrainingArchitecture::parse(&self.architecture).ok_or_else(|| {
            format!(
                "unknown training architecture {:?} — expected one of {}",
                self.architecture,
                TrainingArchitecture::all()
                    .iter()
                    .map(|a| a.name())
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        })?;

        if let Some(0) = self.steps {
            return Err("--steps must be at least 1".into());
        }
        if let Some(s) = self.window_seconds
            && !(s.is_finite() && s > 0.0)
        {
            return Err(format!("--window-seconds must be positive, got {s}"));
        }
        if let Some(lr) = self.learning_rate
            && !(lr.is_finite() && lr > 0.0)
        {
            return Err(format!("--lr must be positive, got {lr}"));
        }
        if let Some(0) = self.width {
            return Err("--width must be at least 1".into());
        }
        if let Some(0) = self.dim {
            return Err("--dim must be at least 1".into());
        }
        if let Some(0) = self.experts {
            return Err("--experts must be at least 1".into());
        }

        if self.width.is_some() && architecture != TrainingArchitecture::Mlp {
            return Err(format!(
                "--width applies only to `mlp`, not `{}`",
                architecture.name()
            ));
        }
        if self.dim.is_some() && architecture != TrainingArchitecture::Attention {
            return Err(format!(
                "--dim applies only to `attention`, not `{}`",
                architecture.name()
            ));
        }
        if self.experts.is_some() && architecture != TrainingArchitecture::Moe {
            return Err(format!(
                "--experts applies only to `moe`, not `{}`",
                architecture.name()
            ));
        }

        let veto_mask = self
            .veto_mask
            .as_deref()
            .map(parse_u64_hex_or_dec)
            .transpose()?;
        let veto_boundaries = self
            .veto_boundaries
            .as_deref()
            .map(parse_boundary_list)
            .transpose()?;

        let length = match (self.steps, self.window_seconds, self.smoke) {
            (Some(n), _, _) => RunLength::FixedSteps(n),
            (None, Some(s), _) => RunLength::SettleThenWindow { window_seconds: s },
            (None, None, true) => RunLength::FixedSteps(SMOKE_STEPS),
            (None, None, false) => RunLength::SettleThenWindow {
                window_seconds: DEFAULT_WINDOW_SECONDS,
            },
        };

        Ok(TrainingArguments {
            architecture,
            length,
            trace: self.trace,
            arm: self.arm,
            repeat: self.repeat,
            smoke: self.smoke,
            learning_rate: self.learning_rate,
            seed: self.seed,
            data_dir: self.data_dir,
            hidden_width: self.width,
            model_dim: self.dim,
            experts: self.experts,
            veto_mask,
            veto_boundaries,
        })
    }
}

/// Normalise legacy `--train <ARCH> ...` argv into `train <ARCH> ...` so
/// existing scripts continue working alongside the `train` subcommand.
pub fn normalise_legacy_train_argv(args: Vec<String>) -> Vec<String> {
    if args.get(1).map(String::as_str) == Some("--train") {
        let mut out = Vec::with_capacity(args.len());
        out.push(args[0].clone());
        out.push("train".into());
        out.extend(args.into_iter().skip(2));
        out
    } else {
        args
    }
}

fn parse_u64_hex_or_dec(raw: &str) -> Result<u64, String> {
    let parsed = match raw.strip_prefix("0x").or_else(|| raw.strip_prefix("0X")) {
        Some(hex) => u64::from_str_radix(hex, 16),
        None => raw.parse::<u64>(),
    };
    parsed.map_err(|_| format!("--veto-mask expects a u64 (decimal or 0x hex), got {raw:?}"))
}

fn parse_boundary_list(raw: &str) -> Result<Vec<u64>, String> {
    let mut list = Vec::new();
    for part in raw.split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        list.push(part.parse::<u64>().map_err(|_| {
            format!("--veto-boundaries expects comma-separated whole numbers, got {part:?}")
        })?);
    }
    if list.is_empty() {
        return Err("--veto-boundaries was given no boundaries".into());
    }
    Ok(list)
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[derive(Parser)]
    struct TestHarness {
        #[command(flatten)]
        train: TrainingCliArgs,
    }

    fn parse_cli(args: &[&str]) -> Result<TrainingArguments, String> {
        let argv = std::iter::once("blaze-bench").chain(args.iter().copied());
        let parsed = TestHarness::try_parse_from(argv).map_err(|e| e.to_string())?;
        parsed.train.into_validated()
    }

    #[test]
    fn parses_all_twelve_architectures_and_aliases() {
        for arch in TrainingArchitecture::all() {
            let parsed = parse_cli(&[arch.name(), "--smoke"]).unwrap();
            assert_eq!(parsed.architecture, arch);
            assert_eq!(parsed.length, RunLength::FixedSteps(SMOKE_STEPS));
        }
        assert_eq!(
            parse_cli(&["gpt-mini", "--smoke"]).unwrap().architecture,
            TrainingArchitecture::GptMini
        );
        assert_eq!(
            parse_cli(&["llama-mini", "--smoke"]).unwrap().architecture,
            TrainingArchitecture::LlamaMini
        );
        assert_eq!(
            parse_cli(&["unet-tiny", "--smoke"]).unwrap().architecture,
            TrainingArchitecture::UnetTiny
        );
        assert_eq!(
            parse_cli(&["lstm", "--smoke"]).unwrap().architecture,
            TrainingArchitecture::LstmChar
        );
    }

    #[test]
    fn rejects_mismatched_shape_flags() {
        assert!(parse_cli(&["cnn", "--width", "2048"]).is_err());
        assert!(parse_cli(&["mlp", "--dim", "257"]).is_err());
        assert!(parse_cli(&["attention", "--experts", "8"]).is_err());
        assert!(parse_cli(&["mlp", "--width", "0"]).is_err());
    }

    #[test]
    fn rejects_conflicting_length_and_veto_flags() {
        assert!(parse_cli(&["mlp", "--steps", "10", "--window-seconds", "5"]).is_err());
        assert!(parse_cli(&["mlp", "--veto-mask", "0x5", "--veto-boundaries", "2,4"]).is_err());
    }

    #[test]
    fn parses_hex_mask_and_boundary_lists() {
        let m = parse_cli(&["mlp", "--veto-mask", "0x2a"]).unwrap();
        assert_eq!(m.veto_mask, Some(0x2a));
        let b = parse_cli(&["attention", "--veto-boundaries", "12, 99, 197"]).unwrap();
        assert_eq!(b.veto_boundaries, Some(vec![12, 99, 197]));
    }

    #[test]
    fn normalises_legacy_double_dash_train_flag() {
        let norm = normalise_legacy_train_argv(vec![
            "blaze-bench".into(),
            "--train".into(),
            "moe".into(),
            "--smoke".into(),
        ]);
        assert_eq!(norm, vec!["blaze-bench", "train", "moe", "--smoke"]);
    }
}
