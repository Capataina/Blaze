//! Trainable workload trait, pinned experiment shapes, and factory re-export.

pub mod adapt_image_workloads;
pub mod adapt_text_workloads;
pub mod construct_trainable_workloads;

pub use construct_trainable_workloads::build;

use crate::training::models::MNIST_PIXELS;
use crate::training::parse_training_cli_args::TrainingArchitecture;
use burn::prelude::*;

pub struct StepMetrics {
    pub loss: f32,
    pub correct: usize,
    pub total: usize,
}

impl StepMetrics {
    pub fn accuracy(&self) -> f64 {
        if self.total == 0 {
            0.0
        } else {
            self.correct as f64 / self.total as f64
        }
    }

    /// Bits per character — the language model's natural unit. Cross-entropy is
    /// in nats, so this is the same number in base 2.
    pub fn bits_per_character(&self) -> f64 {
        self.loss as f64 / std::f64::consts::LN_2
    }
}

/// A real training workload, seen from the loop.
pub trait TrainableWorkload {
    /// Gather a batch, run forward, loss, backward and one optimiser step.
    ///
    /// Returns metrics only when `readback` is set — the caller decides the
    /// cadence, because the readback is a device round trip and the caller is
    /// the thing being timed.
    fn train_step(&mut self, learning_rate: f64, readback: bool) -> Option<StepMetrics>;

    /// One forward pass on the fixed probe batch with frozen weights, returned
    /// flattened with the length of one logical row.
    fn probe(&mut self) -> (Vec<f32>, usize);

    /// Push buffered work out and wait for the device.
    ///
    /// Both halves are load-bearing and neither is sufficient: `flush` empties
    /// Burn's fusion queue, `sync` waits for the GPU. Without this a step's
    /// duration is the time to enqueue it.
    fn sync(&self) -> Result<(), String>;

    fn describe(&self) -> String;

    /// The shape this workload actually built, for the trace's summary.
    ///
    /// Reported by the workload rather than derived from the arguments, so the
    /// trace records what was *constructed* rather than what was *requested*.
    /// The two differ wherever a clamp fires — the CNN's depth is clamped by
    /// the input side — and a summary that echoed the request back would hide
    /// exactly the case worth knowing about.
    fn shape_fields(&self) -> Vec<(String, String)>;

    /// Whether accuracy or bits-per-character is the meaningful readout.
    fn is_language_model(&self) -> bool {
        false
    }
}

/// The step barrier: flush the fusion queue, then wait for the device.
///
/// Both halves are load-bearing and neither is sufficient. `flush` pushes
/// Burn's buffered fusion queue out for execution — its own doc names the
/// fusion backend, which batches ops to build optimisations — and `sync` waits
/// for the GPU to finish them. Without the first, work may still be sitting in
/// the fusion buffer when the clock stops; without the second, it may be in
/// flight. This project's oldest trap is that a timing without a real sync
/// measures how fast Rust enqueues work.
///
/// # Only the training device, and why the probe device is not synced here
///
/// This was written syncing both, on the reasoning that the probe's tensors
/// live on the plain device and a missed barrier would leave work in flight.
/// That is a second device round trip in the timed region of **every** step, to
/// cover a probe that runs twice in an entire run — and it is unnecessary,
/// because the probe ends in `into_data()`, a synchronous readback that blocks
/// until its own work has finished. Nothing else is ever enqueued on the plain
/// device: it holds probe inputs, which are constants uploaded once.
///
/// The removal is uniform across both arms, so it could not have biased the
/// comparison either way — it was simply overhead neither arm needed.
pub(crate) fn sync_training_device(training: &Device) -> Result<(), String> {
    training.flush();
    training
        .sync()
        .map_err(|e| format!("training device sync failed: {e:?}"))
}

// ================================================================
// The production round's workloads
// ================================================================

/// The learning rate this architecture trains at when `--lr` is not given.
///
/// A default, never a floor. The previous shape was `arguments.learning_rate
/// .max(2.0e-2)`, which let a run silently raise a rate the caller had chosen
/// — `--lr 0.00001` on `resnet_mini` trained at 2e-2 while the trace header
/// recorded 1e-5. `--lr` now always wins, and what it overrides is this.
///
/// The values differ because the optimisers do: SGD with momentum on a
/// convolutional net wants a rate two orders of magnitude above AdamW's on a
/// transformer, and a single number across all ten would either crawl or
/// diverge somewhere.
pub fn default_learning_rate(architecture: TrainingArchitecture) -> f64 {
    match architecture {
        // SGD with momentum.
        TrainingArchitecture::ResnetMini => 2.0e-2,
        // AdamW on a recurrent stack.
        TrainingArchitecture::LstmChar => 2.0e-3,
        // AdamW on a transformer, the conventional starting point.
        TrainingArchitecture::GptMini | TrainingArchitecture::LlamaMini => 3.0e-4,
        // U-Net skip reconstruction with AdamW.
        TrainingArchitecture::UnetTiny => 1.0e-3,
        // Everything predating the production round. 1e-4 was chosen because
        // the point is a real gradient step whose loss visibly falls, on
        // networks of very different depth, with no per-architecture tuning —
        // and their recorded numbers depend on it.
        _ => 1.0e-4,
    }
}

/// How many convolutions a residual stack of these widths actually builds.
///
/// Derived rather than written down. The trace carried the literal string `"9"`,
/// which was correct on the day and is a claim nothing computes — the moment
/// `RESNET_WIDTHS` gains a stage, the trace asserts a number the network does
/// not have, and the project's own queue already has a shape screen on these
/// workloads that would do exactly that.
///
/// The count is the stem, two per stage, and one more for each stage that
/// changes shape and therefore needs a 1x1 projection on its skip.
pub fn resnet_convolution_count(stem_channels: usize, widths: &[usize]) -> usize {
    let mut count = 1; // the stem
    let mut channels = stem_channels;
    for (index, width) in widths.iter().enumerate() {
        let stride = if index == 0 { 1 } else { 2 };
        count += 2;
        if channels != *width || stride != 1 {
            count += 1;
        }
        channels = *width;
    }
    count
}

/// Every layer width the autoencoder builds, input through output.
///
/// Derived so the label cannot disagree with the network, and so a test can
/// assert the decoder returns to the pixel count — a property carried only by
/// prose until now, and one whose failure is a shape panic at the first step.
pub fn autoencoder_layer_widths(widths: &[usize]) -> Vec<usize> {
    let mut all = vec![MNIST_PIXELS];
    all.extend(widths.iter().copied());
    all.extend(widths.iter().rev().skip(1).copied());
    all.push(MNIST_PIXELS);
    all
}

/// Label smoothing per architecture. `None` is plain cross-entropy.
///
/// A real classifier smooths its targets; every workload before the production
/// round did not, and their recorded loss values depend on that. So this is
/// keyed per architecture rather than switched on globally.
pub(crate) fn label_smoothing_for(architecture: TrainingArchitecture) -> Option<f32> {
    match architecture {
        TrainingArchitecture::ResnetMini => Some(0.1),
        _ => None,
    }
}

// ------------------------------------------------------------------ shapes

/// Batch size per architecture, matching the measured forward-only cells.
///
/// Changing one of these moves the workload out of the cell it was chosen to
/// mirror, and nothing would report that it had happened.
pub fn batch_size(architecture: TrainingArchitecture) -> usize {
    match architecture {
        TrainingArchitecture::Cnn => 64,
        TrainingArchitecture::Mlp => 256,
        TrainingArchitecture::Attention => 8,
        // The measured forward-only cells, unchanged. `contrastive` is the one
        // where batch is load-bearing beyond cost: its similarity matrix is
        // [batch, batch], so batch is the only quadratic term in the shape and
        // moving it changes what fraction of the runtime the softmax reduction
        // accounts for — which is the property the family exists to pose.
        TrainingArchitecture::Contrastive => 1024,
        TrainingArchitecture::Gemm => 1024,
        TrainingArchitecture::Moe => 256,
        // The production round. `gpt_mini` matches the measured attention
        // cell's batch of 8 so its core sits where this project has numbers;
        // the rest are chosen to keep a step in the tens of milliseconds.
        TrainingArchitecture::GptMini => 8,
        TrainingArchitecture::ResnetMini => 64,
        TrainingArchitecture::LstmChar => 16,
        TrainingArchitecture::Autoencoder => 256,
        TrainingArchitecture::LlamaMini => 8,
        TrainingArchitecture::UnetTiny => 32,
    }
}

/// Sequence length for the language model.
pub const LANGUAGE_MODEL_SEQ: usize = 256;
/// Model width for the language model — the attention cell's `dim`.
pub const LANGUAGE_MODEL_DIM: usize = 256;
/// Attention blocks — the attention cell's `depth`.
pub const LANGUAGE_MODEL_DEPTH: usize = 4;
/// The residual MLP's width. See `define_real_training_models` on why 1025.
pub const RESIDUAL_WIDTH: usize = 1025;
pub const RESIDUAL_DEPTH: usize = 8;
pub const RESIDUAL_EXPANSION: usize = 4;
/// Feature maps per convolutional block.
pub const CONVOLUTIONAL_CHANNELS: usize = 32;

// ---------------------------------------------------- the no-fusion hunt
//
// Every constant below is the shape its graph was MEASURED at forward-only.
// Comparability with those classifications is the whole reason these three
// workloads exist, so a value here is not a tuning knob — changing one moves
// the workload off the cell whose verdict it is being compared against, and
// nothing anywhere would report that it had happened.

/// `contrastive` at `b1024 w1024 emb768 d6` — forward NONE, −3.14% at 1.9×.
pub const CONTRASTIVE_WIDTH: usize = 1024;
pub const CONTRASTIVE_EMBED: usize = 768;
pub const CONTRASTIVE_DEPTH: usize = 6;

/// `gemm` at `b1024 w512 d2` — forward UNCLASSIFIABLE, its +9.62% fusion
/// envelope sitting inside its own ±10.25% band. `d2` is also the shape that
/// produced this project's reproduced 21.5% unfused win on the original
/// five-operation chain.
pub const GEMM_WIDTH: usize = 512;
pub const GEMM_DEPTH: usize = 2;

/// `moe` at `b256 w1024 E4 e4 d4` — forward INTERMEDIATE, −11.35% at 4.8×.
pub const MOE_WIDTH: usize = 1024;
pub const MOE_EXPERTS: usize = 4;
pub const MOE_EXPANSION: usize = 4;
pub const MOE_DEPTH: usize = 4;

// ------------------------------------------- the production round, 2026-08-25
//
// Sized LIGHT on purpose: per-run minutes at MNIST and tiny-Shakespeare scale.
// `gpt_mini` sits at the measured attention cell's core dimensions so a result
// there is at least in the neighbourhood of one this project already has.

/// A real transformer block stack. The core matches the v1 gate shape.
pub const GPT_DIM: usize = 256;
pub const GPT_SEQ: usize = 256;
pub const GPT_DEPTH: usize = 4;
pub const GPT_HEADS: usize = 8;
pub const GPT_EXPANSION: usize = 4;
pub const GPT_DROPOUT: f64 = 0.1;

/// Stem channels, then one residual stage per width. Nine convolutions in all:
/// the stem, two per stage, and a 1x1 projection on each stage that changes
/// shape — which is stages two and three, since the first keeps 32 channels at
/// stride 1 and therefore needs no projection.
pub const RESNET_STEM_CHANNELS: usize = 32;
pub const RESNET_WIDTHS: [usize; 3] = [32, 64, 128];

pub const LSTM_EMBED: usize = 256;
pub const LSTM_HIDDEN: usize = 256;
pub const LSTM_LAYERS: usize = 2;
pub const LSTM_SEQ: usize = 128;
pub const LSTM_DROPOUT: f64 = 0.1;

/// The encoder's descent to the bottleneck; the decoder mirrors it.
pub const AUTOENCODER_WIDTHS: [usize; 3] = [512, 128, 32];

/// Modern LLM decoder (`RMSNorm + RoPE + GQA + SwiGLU`) pinned training shape.
pub const LLAMA_DIM: usize = 256;
pub const LLAMA_SEQ: usize = 256;
pub const LLAMA_DEPTH: usize = 4;
pub const LLAMA_HEADS: usize = 8;
pub const LLAMA_KV_HEADS: usize = 2;
pub const LLAMA_HIDDEN: usize = 688;

/// Tiny U-Net skip-concat encoder-decoder base channel width on MNIST 28×28.
pub const UNET_BASE_CHANNELS: usize = 16;

/// Separates the probe batch's index stream from the training one.
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_residual_stack_builds_the_convolution_count_its_trace_reports() {
        // The trace carried the literal "9". It is derived now, and this is
        // what stops the two disagreeing: stem, two per stage, plus a 1x1
        // projection on each stage that changes shape.
        assert_eq!(
            resnet_convolution_count(RESNET_STEM_CHANNELS, &RESNET_WIDTHS),
            9
        );
        // The first stage keeps 32 channels at stride 1 and therefore needs no
        // projection — which is the whole reason the count is not 1 + 3 * 3.
        assert_eq!(resnet_convolution_count(32, &[32]), 3);
        assert_eq!(resnet_convolution_count(32, &[64]), 4);
        // A stage added later must move the number rather than leave a stale
        // literal behind; that is the failure this function exists to prevent.
        assert_eq!(resnet_convolution_count(32, &[32, 64, 128, 256]), 12);
    }

    #[test]
    fn the_autoencoder_decoder_returns_to_the_pixel_count() {
        // Carried only by prose until now, and its failure is a shape panic at
        // the first step rather than anything a reader would predict.
        let widths = autoencoder_layer_widths(&AUTOENCODER_WIDTHS);
        assert_eq!(widths.first(), Some(&MNIST_PIXELS));
        assert_eq!(widths.last(), Some(&MNIST_PIXELS));
        assert_eq!(widths, vec![784, 512, 128, 32, 128, 512, 784]);
        // The bottleneck is the narrowest point, which is what makes it one.
        assert_eq!(widths.iter().min(), Some(&32));
    }

    #[test]
    fn the_autoencoder_is_symmetric_for_any_descent() {
        // The mirror is `rev().skip(1)`, and the skip is what stops the
        // bottleneck appearing twice.
        assert_eq!(autoencoder_layer_widths(&[64]), vec![784, 64, 784]);
        assert_eq!(
            autoencoder_layer_widths(&[256, 64]),
            vec![784, 256, 64, 256, 784]
        );
    }

    #[test]
    fn label_smoothing_reaches_the_vision_net_and_nothing_else_classifying() {
        // Smoothing changes the loss VALUE, so an architecture that gained it
        // by accident would have its recorded numbers silently invalidated.
        assert_eq!(
            label_smoothing_for(TrainingArchitecture::ResnetMini),
            Some(0.1)
        );
        for other in [
            TrainingArchitecture::Cnn,
            TrainingArchitecture::Mlp,
            TrainingArchitecture::Contrastive,
            TrainingArchitecture::Gemm,
            TrainingArchitecture::Moe,
            TrainingArchitecture::Autoencoder,
        ] {
            assert_eq!(label_smoothing_for(other), None, "{}", other.name());
        }
    }

    #[test]
    fn every_architecture_has_a_positive_default_learning_rate() {
        // `--lr` always wins over these; a zero or negative default would be a
        // network that never trains, reported as a workload that ran.
        for a in TrainingArchitecture::all() {
            let rate = default_learning_rate(a);
            assert!(rate > 0.0 && rate.is_finite(), "{}: {rate}", a.name());
        }
        // The three the production round tuned, pinned so a later edit has to
        // mean it.
        assert_eq!(
            default_learning_rate(TrainingArchitecture::ResnetMini),
            2.0e-2
        );
        assert_eq!(
            default_learning_rate(TrainingArchitecture::LstmChar),
            2.0e-3
        );
        assert_eq!(default_learning_rate(TrainingArchitecture::GptMini), 3.0e-4);
        // And the founding value, which every pre-production recorded number
        // depends on.
        assert_eq!(default_learning_rate(TrainingArchitecture::Cnn), 1.0e-4);
    }
}
