//! One training step, for each of the three real workloads.
//!
//! This is where the project's first backward pass lives. Everything above it
//! — the loop, the phases, the trace — is architecture-blind and talks to a
//! [`TrainableWorkload`]; everything below it is Burn.
//!
//! # The step, and why each part of it is there
//!
//! ```text
//!   gather      host-side, from the corpus, at indices the seeded sampler
//!               chose — identical in both arms by construction
//!   upload      one tensor per input, built fresh each step, because a real
//!               training loop does not reuse one batch
//!   forward     raw logits
//!   loss        cross-entropy, which applies its own log_softmax
//!   backward    the gradients
//!   step        Adam consumes the model and hands it back updated
//! ```
//!
//! The flush and sync are **not** here. They belong to the loop, because the
//! sync is the barrier that both ends the timed step and fires the planner's
//! hook, and a workload that could forget to call it would produce a timing
//! that measured how fast Rust enqueues work.
//!
//! # Two devices, and the reason there are two
//!
//! Autodiff in this Burn revision is a property of the *device*, not a type
//! parameter: `device.autodiff()` returns a device whose tensors join the
//! gradient graph. Training happens there. The verification probe must not —
//! it is a forward pass on frozen weights whose only job is to fingerprint an
//! output, and building a gradient graph for it would be waste plus extra
//! dispatches next to the tally that decides whether the two plans were
//! observed to execute differently.
//!
//! So the probe uses `model.valid()`, which returns the same module on the
//! inner device, against inputs built on the plain device. `valid()` is
//! documented as idempotent and a no-op on a non-autodiff module, so it is safe
//! to call unconditionally.
//!
//! The plain device itself is **not** held past construction. It is used to
//! build the probe's fixed inputs and then dropped, because the only other
//! thing it was ever used for — a second sync every step — turned out to be
//! unnecessary. See `sync_training_device`.
//!
//! # The probe's determinism is a hard requirement
//!
//! `verify_settled_choice` calls the probe twice and attributes any difference
//! to the fusion plan. The probe here holds a **fixed batch**, uploaded once at
//! construction.
//!
//! It used to say the models carry "no dropout and no stochastic layer", and
//! since the production round that is false — three of the four models added on
//! 2026-08-25 carry dropout and one carries batch normalisation. What holds
//! instead is that every stochastic or stateful layer in this Burn revision
//! branches on `input.device().is_autodiff()`, and the probe runs
//! `model.valid()` against plain-device inputs, so all of them take their
//! inference branch. `define_real_training_models` carries the full inventory
//! and the rule that replaced the old one.

use super::define_real_training_models::{
    CharacterLanguageModel, GptMiniLanguageModel, LstmCharLanguageModel, MNIST_PIXELS,
    MnistAutoencoder, MnistContrastiveClassifier, MnistConvolutionalClassifier,
    MnistGemmTowerClassifier, MnistMoeClassifier, MnistResidualClassifier, ResnetMiniClassifier,
    build_causal_mask, build_position_ids, max_useful_pooling_depth,
};
use burn::nn::attention::generate_autoregressive_mask;
use super::load_real_datasets::{
    self, DeterministicSampler, ImageCorpus, MNIST_IMAGES_HELD, TextCorpus,
};
use super::parse_training_arguments::{TrainingArchitecture, TrainingArguments};
use super::schedule_learning_rate::{LearningRateSchedule, ScheduleKind};
use burn::module::AutodiffModule;
use burn::nn::loss::{CrossEntropyLoss, CrossEntropyLossConfig, MseLoss, Reduction};
use burn::optim::momentum::MomentumConfig;
use burn::optim::{AdamConfig, AdamWConfig, GradientsParams, SgdConfig};
use burn::prelude::*;

/// What one step is worth reporting about itself.
///
/// Only produced on readback steps. A step that computed these every time would
/// pay a device round trip inside the region being timed, which is the
/// contamination this project has already measured once.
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

// -------------------------------------------------------------- MNIST arms

/// The forward surface the two MNIST models share.
///
/// Both take flattened, normalised pixels; the convolutional one restores the
/// image shape itself. Unifying at `[batch, 784]` is what lets one workload
/// struct serve both, so the training step exists once rather than twice.
pub trait MnistLogits: AutodiffModule {
    fn logits(&self, pixels: Tensor<2>) -> Tensor<2>;
}

impl MnistLogits for MnistResidualClassifier {
    fn logits(&self, pixels: Tensor<2>) -> Tensor<2> {
        self.forward(pixels)
    }
}

// The no-fusion hunt's three. Each body is already `[batch, width] ->
// [batch, width]` with its own embedding and head, so the adapter is the
// identity — which is the point: they reach the identical training step, and
// the only thing that differs between all five MNIST arms is the graph.
impl MnistLogits for MnistContrastiveClassifier {
    fn logits(&self, pixels: Tensor<2>) -> Tensor<2> {
        self.forward(pixels)
    }
}

impl MnistLogits for MnistGemmTowerClassifier {
    fn logits(&self, pixels: Tensor<2>) -> Tensor<2> {
        self.forward(pixels)
    }
}

impl MnistLogits for MnistMoeClassifier {
    fn logits(&self, pixels: Tensor<2>) -> Tensor<2> {
        self.forward(pixels)
    }
}

impl MnistLogits for MnistConvolutionalClassifier {
    fn logits(&self, pixels: Tensor<2>) -> Tensor<2> {
        let [batch, _] = pixels.dims();
        self.forward(pixels.reshape([batch, 1, 28, 28]))
    }
}

struct MnistWorkload<M: MnistLogits> {
    /// `Option` because `ModuleOptimizer::step` consumes the module and returns
    /// it. There is no `Default` to swap in, so the model is taken out and put
    /// back each step.
    model: Option<M>,
    optimiser: burn::optim::ModuleOptimizer,
    corpus: ImageCorpus,
    sampler: DeterministicSampler,
    batch: usize,
    device: Device,
    /// Built once rather than per step, and carrying the label smoothing the
    /// production round asks for. `smoothing: None` is exactly the previous
    /// behaviour — the founding arms' loss values are unchanged by this, which
    /// is checkable against the recorded smoke numbers rather than asserted.
    loss: CrossEntropyLoss,
    probe_pixels: Tensor<2>,
    label: String,
    shape: Vec<(String, String)>,
}

impl<M: MnistLogits> TrainableWorkload for MnistWorkload<M> {
    fn train_step(&mut self, learning_rate: f64, readback: bool) -> Option<StepMetrics> {
        let indices = self.sampler.indices(self.batch, self.corpus.count);
        let (pixels, labels) = self.corpus.gather(&indices);

        let inputs = Tensor::<2>::from_data(
            TensorData::new(pixels, [self.batch, MNIST_PIXELS]),
            &self.device,
        );
        let targets = Tensor::<1, Int>::from_data(
            TensorData::new(labels, [self.batch]),
            &self.device,
        );

        let model = self.model.take().expect("model is only absent mid-step");
        let logits = model.logits(inputs);
        let loss = self.loss.forward(logits.clone(), targets.clone());

        let gradients = loss.backward();
        let gradients = GradientsParams::from_grads(gradients, &model);
        self.model = Some(self.optimiser.step(learning_rate, model, gradients));

        if !readback {
            return None;
        }
        // argmax keeps the reduced dimension at size 1, so the squeeze is not
        // cosmetic — without it the comparison is against a [batch, 1] tensor
        // and does not mean what it reads as.
        let predicted = logits.argmax(1).squeeze_dim::<1>(1);
        let correct: i32 = predicted.equal(targets).int().sum().into_scalar();
        Some(StepMetrics {
            loss: loss.into_scalar(),
            correct: correct.max(0) as usize,
            total: self.batch,
        })
    }

    fn probe(&mut self) -> (Vec<f32>, usize) {
        let frozen = self
            .model
            .as_ref()
            .expect("model is only absent mid-step")
            .valid();
        let logits = frozen.logits(self.probe_pixels.clone());
        let row = logits.dims()[1];
        (logits.into_data().iter::<f32>().collect(), row)
    }

    fn sync(&self) -> Result<(), String> {
        sync_training_device(&self.device)
    }

    fn describe(&self) -> String {
        self.label.clone()
    }

    fn shape_fields(&self) -> Vec<(String, String)> {
        self.shape.clone()
    }
}

// ------------------------------------------------------- the language model

struct LanguageModelWorkload {
    model: Option<CharacterLanguageModel>,
    optimiser: burn::optim::ModuleOptimizer,
    corpus: TextCorpus,
    sampler: DeterministicSampler,
    batch: usize,
    seq: usize,
    vocab: usize,
    device: Device,
    positions: Tensor<2, Int>,
    mask: Tensor<3>,
    probe_tokens: Tensor<2, Int>,
    probe_positions: Tensor<2, Int>,
    probe_mask: Tensor<3>,
    label: String,
    shape: Vec<(String, String)>,
}

impl TrainableWorkload for LanguageModelWorkload {
    fn train_step(&mut self, learning_rate: f64, readback: bool) -> Option<StepMetrics> {
        let starts = self.sampler.indices(self.batch, self.corpus.len());
        let (inputs, targets) = self.corpus.gather(&starts, self.seq);
        let rows = self.batch * self.seq;

        let tokens =
            Tensor::<2, Int>::from_data(TensorData::new(inputs, [self.batch, self.seq]), &self.device);
        let targets =
            Tensor::<1, Int>::from_data(TensorData::new(targets, [rows]), &self.device);

        let model = self.model.take().expect("model is only absent mid-step");
        let logits = model.forward(tokens, self.positions.clone(), self.mask.clone());
        // Cross-entropy has no rank-3 form: it wants [rows, classes] against
        // [rows]. Flattening the batch and sequence axes together is what makes
        // every position its own training example, which is the whole reason a
        // language model gets seq times the gradient signal per step.
        let flat = logits.clone().reshape([rows, self.vocab]);
        let loss =
            CrossEntropyLoss::new(None, &flat.device()).forward(flat.clone(), targets.clone());

        let gradients = loss.backward();
        let gradients = GradientsParams::from_grads(gradients, &model);
        self.model = Some(self.optimiser.step(learning_rate, model, gradients));

        if !readback {
            return None;
        }
        let predicted = flat.argmax(1).squeeze_dim::<1>(1);
        let correct: i32 = predicted.equal(targets).int().sum().into_scalar();
        Some(StepMetrics {
            loss: loss.into_scalar(),
            correct: correct.max(0) as usize,
            total: rows,
        })
    }

    fn probe(&mut self) -> (Vec<f32>, usize) {
        let frozen = self
            .model
            .as_ref()
            .expect("model is only absent mid-step")
            .valid();
        let logits = frozen.forward(
            self.probe_tokens.clone(),
            self.probe_positions.clone(),
            self.probe_mask.clone(),
        );
        // One row is one position's distribution over the vocabulary, which is
        // what makes the fingerprint's per-row argmax the model's actual
        // prediction rather than an arbitrary slice.
        (logits.into_data().iter::<f32>().collect(), self.vocab)
    }

    fn sync(&self) -> Result<(), String> {
        sync_training_device(&self.device)
    }

    fn describe(&self) -> String {
        self.label.clone()
    }

    fn shape_fields(&self) -> Vec<(String, String)> {
        self.shape.clone()
    }

    fn is_language_model(&self) -> bool {
        true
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
fn sync_training_device(training: &Device) -> Result<(), String> {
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
        TrainingArchitecture::GptMini => 3.0e-4,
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
fn label_smoothing_for(architecture: TrainingArchitecture) -> Option<f32> {
    match architecture {
        TrainingArchitecture::ResnetMini => Some(0.1),
        _ => None,
    }
}

impl MnistLogits for ResnetMiniClassifier {
    fn logits(&self, pixels: Tensor<2>) -> Tensor<2> {
        let [batch, _] = pixels.dims();
        self.forward(pixels.reshape([batch, 1, 28, 28]))
    }
}

// -------------------------------------------------------- character models

/// Run-constant tensors a character model may need.
///
/// Positions and the causal mask are constants of the run, built once and
/// handed to every step. They are arguments rather than module fields because
/// a float tensor cannot be a module member at all, and because a `Bool` one
/// that could be would then be moved by `valid()` — putting the probe's mask on
/// a different device from its inputs, which is a failure that would surface as
/// a device mismatch a long way from its cause.
pub struct CharacterModelInputs {
    positions: Tensor<2, Int>,
    causal: Tensor<3, Bool>,
}

/// The forward surface the two character language models share.
pub trait CharLogits: AutodiffModule {
    /// `[batch, seq]` ids -> `[batch, seq, vocab]` raw logits.
    fn logits(&self, tokens: Tensor<2, Int>, aux: &CharacterModelInputs) -> Tensor<3>;
}

impl CharLogits for GptMiniLanguageModel {
    fn logits(&self, tokens: Tensor<2, Int>, aux: &CharacterModelInputs) -> Tensor<3> {
        self.forward(tokens, aux.positions.clone(), aux.causal.clone())
    }
}

impl CharLogits for LstmCharLanguageModel {
    fn logits(&self, tokens: Tensor<2, Int>, _aux: &CharacterModelInputs) -> Tensor<3> {
        // A recurrence carries order in its state and cannot look ahead, so it
        // needs neither a positional embedding nor a causal mask. That absence
        // is the architecture, not an omission.
        self.forward(tokens)
    }
}

struct CharacterModelWorkload<M: CharLogits> {
    model: Option<M>,
    optimiser: burn::optim::ModuleOptimizer,
    loss: CrossEntropyLoss,
    corpus: TextCorpus,
    sampler: DeterministicSampler,
    batch: usize,
    seq: usize,
    vocab: usize,
    device: Device,
    inputs: CharacterModelInputs,
    probe_tokens: Tensor<2, Int>,
    probe_inputs: CharacterModelInputs,
    label: String,
    shape: Vec<(String, String)>,
}

impl<M: CharLogits> TrainableWorkload for CharacterModelWorkload<M> {
    fn train_step(&mut self, learning_rate: f64, readback: bool) -> Option<StepMetrics> {
        let starts = self.sampler.indices(self.batch, self.corpus.len());
        let (inputs, targets) = self.corpus.gather(&starts, self.seq);
        let rows = self.batch * self.seq;

        let tokens = Tensor::<2, Int>::from_data(
            TensorData::new(inputs, [self.batch, self.seq]),
            &self.device,
        );
        let targets =
            Tensor::<1, Int>::from_data(TensorData::new(targets, [rows]), &self.device);

        let model = self.model.take().expect("model is only absent mid-step");
        let logits = model.logits(tokens, &self.inputs);
        // Cross-entropy takes [rows, classes] against [rows], so batch and
        // sequence fold together and every position becomes its own training
        // example.
        let flat = logits.reshape([rows, self.vocab]);
        let loss = self.loss.forward(flat.clone(), targets.clone());

        let gradients = loss.backward();
        let gradients = GradientsParams::from_grads(gradients, &model);
        self.model = Some(self.optimiser.step(learning_rate, model, gradients));

        if !readback {
            return None;
        }
        let predicted = flat.argmax(1).squeeze_dim::<1>(1);
        let correct: i32 = predicted.equal(targets).int().sum().into_scalar();
        Some(StepMetrics {
            loss: loss.into_scalar(),
            correct: correct.max(0) as usize,
            total: rows,
        })
    }

    fn probe(&mut self) -> (Vec<f32>, usize) {
        let frozen = self
            .model
            .as_ref()
            .expect("model is only absent mid-step")
            .valid();
        let logits = frozen.logits(self.probe_tokens.clone(), &self.probe_inputs);
        (logits.into_data().iter::<f32>().collect(), self.vocab)
    }

    fn sync(&self) -> Result<(), String> {
        sync_training_device(&self.device)
    }

    fn describe(&self) -> String {
        self.label.clone()
    }

    fn shape_fields(&self) -> Vec<(String, String)> {
        self.shape.clone()
    }

    fn is_language_model(&self) -> bool {
        true
    }
}

// ------------------------------------------------------------ autoencoder

/// The autoencoder's step, which shares nothing with the classifiers.
///
/// Its target **is** its input, so no labels are gathered; its loss is a mean
/// squared error rather than a cross-entropy, so no softmax appears anywhere in
/// the forward or the backward graph. That is the whole reason it is in the
/// repertoire, and it is why it gets its own workload rather than another
/// `MnistLogits` implementation.
struct AutoencoderWorkload {
    model: Option<MnistAutoencoder>,
    optimiser: burn::optim::ModuleOptimizer,
    corpus: ImageCorpus,
    sampler: DeterministicSampler,
    batch: usize,
    device: Device,
    probe_pixels: Tensor<2>,
    label: String,
    shape: Vec<(String, String)>,
}

impl TrainableWorkload for AutoencoderWorkload {
    fn train_step(&mut self, learning_rate: f64, readback: bool) -> Option<StepMetrics> {
        let indices = self.sampler.indices(self.batch, self.corpus.count);
        let (pixels, _labels) = self.corpus.gather(&indices);
        let inputs = Tensor::<2>::from_data(
            TensorData::new(pixels, [self.batch, MNIST_PIXELS]),
            &self.device,
        );

        let model = self.model.take().expect("model is only absent mid-step");
        let reconstruction = model.forward(inputs.clone());
        // `Reduction::Mean`, never `BatchMean` — MSE panics on that variant at
        // runtime rather than rejecting it at compile time.
        let loss = MseLoss::new().forward(reconstruction, inputs, Reduction::Mean);

        let gradients = loss.backward();
        let gradients = GradientsParams::from_grads(gradients, &model);
        self.model = Some(self.optimiser.step(learning_rate, model, gradients));

        if !readback {
            return None;
        }
        Some(StepMetrics {
            loss: loss.into_scalar(),
            // No classes, so no accuracy. Zeroes here would render as 0% and
            // read as a broken classifier; the architecture's
            // `is_reconstruction()` is what tells the trace to omit the field.
            correct: 0,
            total: 0,
        })
    }

    fn probe(&mut self) -> (Vec<f32>, usize) {
        let frozen = self
            .model
            .as_ref()
            .expect("model is only absent mid-step")
            .valid();
        let out = frozen.forward(self.probe_pixels.clone());
        (out.into_data().iter::<f32>().collect(), MNIST_PIXELS)
    }

    fn sync(&self) -> Result<(), String> {
        sync_training_device(&self.device)
    }

    fn describe(&self) -> String {
        self.label.clone()
    }

    fn shape_fields(&self) -> Vec<(String, String)> {
        self.shape.clone()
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

/// Separates the probe batch's index stream from the training one.
///
/// The probe draws from its own sampler so that whether verification ever fires
/// cannot change which examples training sees. Sharing one stream would make
/// the two arms diverge exactly when the planner settles — which is the moment
/// the comparison is about.
/// Deliberately **not** `DeterministicSampler`'s own internal salt: that
/// constructor XORs the seed with `0x9E37_79B9_7F4A_7C15`, so salting with the
/// same value here would cancel it and hand the probe the exact training
/// stream — the failure this constant exists to prevent, wearing its own
/// mechanism.
const PROBE_STREAM_SALT: u64 = 0xA5A5_1234_C0FF_EE01;

/// Build the workload named by the arguments.
///
/// `device` is the plain device the caller already holds; the autodiff device
/// is derived here so no caller can forget to derive it, and so nobody can call
/// `autodiff()` twice on one device, which panics.
pub fn build(
    arguments: &TrainingArguments,
    device: &Device,
) -> Result<(Box<dyn TrainableWorkload>, LearningRateSchedule), String> {
    let training_device = device.clone().autodiff();
    training_device.seed(arguments.seed);
    // The plain device is seeded identically so that anything constructed on it
    // — currently only probe inputs, which are gathered rather than sampled —
    // cannot become a second source of divergence between the arms.
    device.seed(arguments.seed);

    let batch = batch_size(arguments.architecture);
    // Resolved once. `--lr` always wins; this is what it overrides.
    let learning_rate = arguments
        .learning_rate
        .unwrap_or_else(|| default_learning_rate(arguments.architecture));

    match arguments.architecture {
        TrainingArchitecture::Cnn
        | TrainingArchitecture::Mlp
        | TrainingArchitecture::Contrastive
        | TrainingArchitecture::Gemm
        | TrainingArchitecture::Moe
        | TrainingArchitecture::ResnetMini
        | TrainingArchitecture::Autoencoder => {
            let corpus = load_real_datasets::load_mnist_training_images(MNIST_IMAGES_HELD);
            if corpus.count == 0 {
                return Err("MNIST loaded zero images".into());
            }
            // A fixed batch, taken from a separate sampler seeded off the run's
            // seed. Separate so that adding a probe cannot shift the training
            // stream — the two arms must draw the same training batches whether
            // or not verification ever fires.
            let probe_indices =
                DeterministicSampler::new(arguments.seed ^ PROBE_STREAM_SALT)
                    .indices(batch, corpus.count);
            let (probe_pixels, _) = corpus.gather(&probe_indices);
            let probe_pixels = Tensor::<2>::from_data(
                TensorData::new(probe_pixels, [batch, MNIST_PIXELS]),
                device,
            );

            let optimiser = AdamConfig::new().init();
            let sampler = DeterministicSampler::new(arguments.seed);
            // `with_smoothing(None)` is the plain cross-entropy every arm
            // before the production round used; only `resnet_mini` asks for a
            // value. Built here so all five classification arms share one
            // construction rather than five that could drift.
            let classification_loss = CrossEntropyLossConfig::new()
                .with_smoothing(label_smoothing_for(arguments.architecture))
                .init(&training_device);

            // ---------------------------------------- the production round
            //
            // Both of these build their own optimiser and schedule, so neither
            // goes through the macro below: a real vision net trains with SGD
            // and momentum on a step-decayed rate, and an autoencoder has a
            // different loss entirely.
            if arguments.architecture == TrainingArchitecture::Autoencoder {
                let model = MnistAutoencoder::new(&AUTOENCODER_WIDTHS, &training_device);
                let widths = autoencoder_layer_widths(&AUTOENCODER_WIDTHS)
                    .iter()
                    .map(|w| w.to_string())
                    .collect::<Vec<_>>()
                    .join("-");
                return Ok((
                    Box::new(AutoencoderWorkload {
                        model: Some(model),
                        optimiser: AdamWConfig::new().with_weight_decay(0.01).init(),
                        corpus,
                        sampler,
                        batch,
                        device: training_device,
                        probe_pixels,
                        label: format!(
                            "autoencoder on MNIST · [{batch}x{MNIST_PIXELS}] -> {widths}, \
                             MSE reconstruction"
                        ),
                        shape: vec![
                            ("batch".into(), batch.to_string()),
                            ("layer_widths".into(), widths),
                            ("objective".into(), "mse-reconstruction".into()),
                            ("optimiser".into(), "adamw wd=0.01".into()),
                        ],
                    }) as Box<dyn TrainableWorkload>,
                    LearningRateSchedule::fixed(learning_rate),
                ));
            }

            if arguments.architecture == TrainingArchitecture::ResnetMini {
                let model = ResnetMiniClassifier::new(
                    RESNET_STEM_CHANNELS,
                    &RESNET_WIDTHS,
                    &training_device,
                );
                let widths = RESNET_WIDTHS
                    .iter()
                    .map(|w| w.to_string())
                    .collect::<Vec<_>>()
                    .join("-");
                // SGD with momentum, which is what a residual vision net is
                // actually trained with. `with_momentum` takes an Option here,
                // unlike AdamW's bare-f32 weight decay — the two optimiser
                // configs in this framework do not share a shape.
                let optimiser = SgdConfig::new()
                    .with_momentum(Some(MomentumConfig::new()))
                    .init();
                let schedule = LearningRateSchedule {
                    kind: ScheduleKind::StepDecay {
                        every: 400,
                        decay: 0.5,
                    },
                    peak: learning_rate,
                    warmup_steps: 0,
                    horizon: 2_000,
                    floor_fraction: 0.01,
                };
                return Ok((
                    Box::new(MnistWorkload {
                        model: Some(model),
                        optimiser,
                        corpus,
                        sampler,
                        batch,
                        device: training_device,
                        loss: classification_loss,
                        probe_pixels,
                        label: format!(
                            "resnet_mini on MNIST · [{batch}x1x28x28] -> stem{RESNET_STEM_CHANNELS} \
                             -> (conv-bn-relu x2 + skip) stages {widths} -> gap -> 10"
                        ),
                        shape: vec![
                            ("batch".into(), batch.to_string()),
                            ("stem_channels".into(), RESNET_STEM_CHANNELS.to_string()),
                            ("stage_widths".into(), widths),
                            (
                                "convolutions".into(),
                                resnet_convolution_count(RESNET_STEM_CHANNELS, &RESNET_WIDTHS)
                                    .to_string(),
                            ),
                            (
                                "label_smoothing".into(),
                                label_smoothing_for(arguments.architecture)
                                    .map(|v| v.to_string())
                                    .unwrap_or_else(|| "none".into()),
                            ),
                            ("optimiser".into(), "sgd momentum=0.9".into()),
                        ],
                    }) as Box<dyn TrainableWorkload>,
                    schedule,
                ));
            }

            // One local macro rather than three more copies of the struct
            // literal. It serves the three no-fusion-hunt arms below; the cnn
            // and mlp arms further down still write theirs out, deliberately
            // untouched by this change. Every MNIST-shaped body reaches the
            // SAME training step —
            // gather, forward, cross-entropy, backward, Adam — which is what
            // makes these three new architectures comparable with the two that
            // came before rather than five separately-written programs.
            macro_rules! mnist_workload {
                ($model:expr, $label:expr, $shape:expr) => {
                    Ok((Box::new(MnistWorkload {
                        model: Some($model),
                        optimiser,
                        corpus,
                        sampler,
                        batch,
                        device: training_device,
                        loss: classification_loss,
                        probe_pixels,
                        label: $label,
                        shape: $shape,
                    } ) as Box<dyn TrainableWorkload>,
                    // Every workload predating the production round trained at
                    // a constant rate, and their numbers must not move because
                    // the schedule module appeared.
                    LearningRateSchedule::fixed(learning_rate)))
                };
            }

            if arguments.architecture == TrainingArchitecture::Contrastive {
                let model = MnistContrastiveClassifier::new(
                    CONTRASTIVE_WIDTH,
                    CONTRASTIVE_EMBED,
                    CONTRASTIVE_DEPTH,
                    &training_device,
                );
                return mnist_workload!(
                    model,
                    format!(
                        "contrastive on MNIST · [{batch}x{MNIST_PIXELS}] -> trunk{CONTRASTIVE_WIDTH} \
                         -> (proj->{CONTRASTIVE_EMBED}, p@pT [{batch}x{batch}], softmax dim1, @p, \
                         proj->{CONTRASTIVE_WIDTH}, +res) x{CONTRASTIVE_DEPTH} -> 10"
                    ),
                    vec![
                        ("batch".into(), batch.to_string()),
                        ("width".into(), CONTRASTIVE_WIDTH.to_string()),
                        ("embed".into(), CONTRASTIVE_EMBED.to_string()),
                        ("depth".into(), CONTRASTIVE_DEPTH.to_string()),
                    ]
                );
            }
            if arguments.architecture == TrainingArchitecture::Gemm {
                let model =
                    MnistGemmTowerClassifier::new(GEMM_WIDTH, GEMM_DEPTH, &training_device);
                return mnist_workload!(
                    model,
                    format!(
                        "gemm tower on MNIST · [{batch}x{MNIST_PIXELS}] -> \
                         (matmul{GEMM_WIDTH}->relu) x{GEMM_DEPTH} -> matmul -> 10"
                    ),
                    vec![
                        ("batch".into(), batch.to_string()),
                        ("width".into(), GEMM_WIDTH.to_string()),
                        ("depth".into(), GEMM_DEPTH.to_string()),
                    ]
                );
            }
            if arguments.architecture == TrainingArchitecture::Moe {
                // The one swept axis on these three. `None` keeps 4, the
                // measured cell; the bench's E=2/4/8 all classify intermediate
                // with the winning cut set invariant across them.
                let experts = arguments.experts.unwrap_or(MOE_EXPERTS);
                let model = MnistMoeClassifier::new(
                    MOE_WIDTH,
                    experts,
                    MOE_EXPANSION,
                    MOE_DEPTH,
                    &training_device,
                );
                return mnist_workload!(
                    model,
                    format!(
                        "moe on MNIST · [{batch}x{MNIST_PIXELS}] -> (gate->softmax[{experts}] -> \
                         {experts} x(Linear x{MOE_EXPANSION} -> Gelu -> Linear) -> weighted sum \
                         + res) x{MOE_DEPTH} @ {MOE_WIDTH}w -> 10"
                    ),
                    vec![
                        ("batch".into(), batch.to_string()),
                        ("width".into(), MOE_WIDTH.to_string()),
                        ("experts".into(), experts.to_string()),
                        ("expansion".into(), MOE_EXPANSION.to_string()),
                        ("depth".into(), MOE_DEPTH.to_string()),
                    ]
                );
            }

            if arguments.architecture == TrainingArchitecture::Cnn {
                let depth = max_useful_pooling_depth(28);
                let model = MnistConvolutionalClassifier::new(
                    CONVOLUTIONAL_CHANNELS,
                    depth,
                    &training_device,
                );
                Ok((Box::new(MnistWorkload {
                    model: Some(model),
                    optimiser,
                    corpus,
                    sampler,
                    batch,
                    device: training_device,
                    loss: classification_loss,
                    probe_pixels,
                    label: format!(
                        "cnn on MNIST · [{batch}x1x28x28] -> (conv3x3 -> relu -> pool2) x{depth} \
                         @ {CONVOLUTIONAL_CHANNELS}ch -> 10"
                    ),
                    // `depth` is the CLAMPED value, not a requested one — the
                    // whole reason the workload reports its own shape.
                    shape: vec![
                        ("batch".into(), batch.to_string()),
                        ("channels".into(), CONVOLUTIONAL_CHANNELS.to_string()),
                        ("depth".into(), depth.to_string()),
                    ],
                }), LearningRateSchedule::fixed(learning_rate)))
            } else {
                // The screen axis. `None` keeps 1025, which is the measured
                // cell; the alternative — defaulting to a rounder number —
                // would move the workload into a different fusion class with
                // nothing reporting that it had happened.
                let width = arguments.hidden_width.unwrap_or(RESIDUAL_WIDTH);
                let model = MnistResidualClassifier::new(
                    width,
                    RESIDUAL_EXPANSION,
                    RESIDUAL_DEPTH,
                    &training_device,
                );
                Ok((Box::new(MnistWorkload {
                    model: Some(model),
                    optimiser,
                    corpus,
                    sampler,
                    batch,
                    device: training_device,
                    loss: classification_loss,
                    probe_pixels,
                    label: format!(
                        "mlp on MNIST · [{batch}x{MNIST_PIXELS}] -> [{width} \
                         x{RESIDUAL_EXPANSION} residual block]x{RESIDUAL_DEPTH} -> 10"
                    ),
                    shape: vec![
                        ("batch".into(), batch.to_string()),
                        ("hidden_width".into(), width.to_string()),
                        ("expansion".into(), RESIDUAL_EXPANSION.to_string()),
                        ("depth".into(), RESIDUAL_DEPTH.to_string()),
                    ],
                }), LearningRateSchedule::fixed(learning_rate)))
            }
        }
        TrainingArchitecture::GptMini | TrainingArchitecture::LstmChar => {
            let is_gpt = arguments.architecture == TrainingArchitecture::GptMini;
            let seq = if is_gpt { GPT_SEQ } else { LSTM_SEQ };
            let corpus = load_character_corpus_checked(arguments, seq)?;
            let vocab = corpus.vocab;

            // The causal mask, from Burn's own helper. TRUE MEANS MASKED OUT —
            // verified in the vendored source rather than assumed, because the
            // opposite convention would train the model to predict the token it
            // was just given and the loss would collapse toward zero while
            // every pass line still read green.
            // Built at full size for the transformer and at minimum size for
            // the recurrence, which reads neither. A `[16, 128, 128]` bool mask
            // and its position ids were previously constructed twice — once for
            // training and once for the probe — and then discarded by
            // `LstmCharLanguageModel::logits`, which takes `_aux`. Two device
            // allocations for nothing.
            let aux_batch = if is_gpt { batch } else { 1 };
            let aux_seq = if is_gpt { seq } else { 1 };
            let inputs = CharacterModelInputs {
                positions: build_position_ids(aux_batch, aux_seq, &training_device),
                causal: generate_autoregressive_mask(aux_batch, aux_seq, &training_device),
            };
            let probe_inputs = CharacterModelInputs {
                positions: build_position_ids(aux_batch, aux_seq, device),
                causal: generate_autoregressive_mask(aux_batch, aux_seq, device),
            };

            let probe_starts = DeterministicSampler::new(arguments.seed ^ PROBE_STREAM_SALT)
                .indices(batch, corpus.len());
            let (probe_ids, _) = corpus.gather(&probe_starts, seq);
            let probe_tokens =
                Tensor::<2, Int>::from_data(TensorData::new(probe_ids, [batch, seq]), device);

            // Label smoothing on the transformer, as a real language model is
            // trained; the recurrent model is left plain so the two differ in
            // architecture rather than in two things at once. Bound to a name
            // so the trace reports the value that was used rather than a
            // literal repeated beside it.
            let smoothing = if is_gpt { Some(0.1f32) } else { None };
            let loss = CrossEntropyLossConfig::new()
                .with_smoothing(smoothing)
                .init(&training_device);
            let smoothing_label = smoothing
                .map(|v| v.to_string())
                .unwrap_or_else(|| "none".into());
            let sampler = DeterministicSampler::new(arguments.seed);

            if is_gpt {
                let model = GptMiniLanguageModel::new(
                    vocab,
                    GPT_DIM,
                    seq,
                    GPT_DEPTH,
                    GPT_HEADS,
                    GPT_EXPANSION,
                    GPT_DROPOUT,
                    &training_device,
                );
                // Cosine with linear warmup, the transformer's schedule. The
                // horizon is fixed here and NOT taken from the run's length —
                // see `schedule_learning_rate` for why that distinction is what
                // keeps the three arms computing the same gradients.
                let schedule = LearningRateSchedule {
                    kind: ScheduleKind::CosineWithWarmup,
                    peak: learning_rate,
                    warmup_steps: 100,
                    horizon: 2_000,
                    floor_fraction: 0.1,
                };
                return Ok((
                    Box::new(CharacterModelWorkload {
                        model: Some(model),
                        optimiser: AdamWConfig::new().with_weight_decay(0.01).init(),
                        loss,
                        sampler,
                        batch,
                        seq,
                        vocab,
                        device: training_device,
                        inputs,
                        probe_tokens,
                        probe_inputs,
                        label: format!(
                            "gpt_mini on tiny-Shakespeare · [{batch}x{seq}] -> (LN -> MHA{GPT_HEADS}h \
                             -> res -> LN -> MLP x{GPT_EXPANSION} -> res) x{GPT_DEPTH} @ {GPT_DIM}d \
                             -> {vocab} chars"
                        ),
                        shape: vec![
                            ("batch".into(), batch.to_string()),
                            ("seq".into(), seq.to_string()),
                            ("model_dim".into(), GPT_DIM.to_string()),
                            ("heads".into(), GPT_HEADS.to_string()),
                            ("depth".into(), GPT_DEPTH.to_string()),
                            ("dropout".into(), GPT_DROPOUT.to_string()),
                            ("label_smoothing".into(), smoothing_label),
                            ("optimiser".into(), "adamw wd=0.01".into()),
                            ("vocab".into(), vocab.to_string()),
                        ],
                        corpus,
                    }) as Box<dyn TrainableWorkload>,
                    schedule,
                ));
            }

            let model = LstmCharLanguageModel::new(
                vocab,
                LSTM_EMBED,
                LSTM_HIDDEN,
                LSTM_LAYERS,
                LSTM_DROPOUT,
                &training_device,
            );
            Ok((
                Box::new(CharacterModelWorkload {
                    model: Some(model),
                    optimiser: AdamWConfig::new().with_weight_decay(0.01).init(),
                    loss,
                    sampler,
                    batch,
                    seq,
                    vocab,
                    device: training_device,
                    inputs,
                    probe_tokens,
                    probe_inputs,
                    label: format!(
                        "lstm_char on tiny-Shakespeare · [{batch}x{seq}] -> embed{LSTM_EMBED} -> \
                         LSTM x{LSTM_LAYERS} @ {LSTM_HIDDEN}h -> {vocab} chars"
                    ),
                    shape: vec![
                        ("batch".into(), batch.to_string()),
                        ("seq".into(), seq.to_string()),
                        ("embed".into(), LSTM_EMBED.to_string()),
                        ("hidden".into(), LSTM_HIDDEN.to_string()),
                        ("layers".into(), LSTM_LAYERS.to_string()),
                        ("dropout".into(), LSTM_DROPOUT.to_string()),
                        ("optimiser".into(), "adamw wd=0.01".into()),
                        ("vocab".into(), vocab.to_string()),
                    ],
                    corpus,
                }) as Box<dyn TrainableWorkload>,
                LearningRateSchedule::fixed(learning_rate),
            ))
        }
        TrainingArchitecture::Attention => {
            let corpus = load_character_corpus_checked(arguments, LANGUAGE_MODEL_SEQ)?;
            let seq = LANGUAGE_MODEL_SEQ;
            let vocab = corpus.vocab;

            // The screen axis. 256 is the measured cell; 257 and 384 are the
            // candidates. 384 is divisible by 128 and still refused fusion
            // forward-only, which is why this is a separate axis from the
            // MLP's alignment one rather than the same finding twice.
            let dim = arguments.model_dim.unwrap_or(LANGUAGE_MODEL_DIM);
            let model = CharacterLanguageModel::new(
                vocab,
                dim,
                seq,
                LANGUAGE_MODEL_DEPTH,
                &training_device,
            );

            let positions = build_position_ids(batch, seq, &training_device);
            let mask = build_causal_mask(batch, seq, &training_device);

            let probe_starts =
                DeterministicSampler::new(arguments.seed ^ PROBE_STREAM_SALT)
                    .indices(batch, corpus.len());
            let (probe_inputs, _) = corpus.gather(&probe_starts, seq);
            let probe_tokens = Tensor::<2, Int>::from_data(
                TensorData::new(probe_inputs, [batch, seq]),
                device,
            );

            Ok((Box::new(LanguageModelWorkload {
                model: Some(model),
                optimiser: AdamConfig::new().init(),
                sampler: DeterministicSampler::new(arguments.seed),
                batch,
                seq,
                vocab,
                device: training_device,
                positions,
                mask,
                probe_tokens,
                probe_positions: build_position_ids(batch, seq, device),
                probe_mask: build_causal_mask(batch, seq, device),
                label: format!(
                    "attention LM on tiny-Shakespeare · [{batch}x{seq}] -> \
                     (causal QK^T, scale, softmax, @V, proj) x{LANGUAGE_MODEL_DEPTH} \
                     @ {dim}d -> {vocab} chars"
                ),
                shape: vec![
                    ("batch".into(), batch.to_string()),
                    ("seq".into(), seq.to_string()),
                    ("model_dim".into(), dim.to_string()),
                    ("depth".into(), LANGUAGE_MODEL_DEPTH.to_string()),
                    ("vocab".into(), vocab.to_string()),
                ],
                corpus,
            }), LearningRateSchedule::fixed(learning_rate)))
        }
    }
}

/// Load the character corpus and refuse one too short to draw a window from.
///
/// A corpus shorter than `seq + 1` makes every batch element the same clamped
/// window, which trains perfectly happily on one sentence and reports a
/// beautifully falling loss. Caught here rather than discovered in the numbers.
fn load_character_corpus_checked(
    arguments: &TrainingArguments,
    seq: usize,
) -> Result<TextCorpus, String> {
    let corpus = load_real_datasets::load_character_corpus(&arguments.data_dir)?;
    let needed = seq * 16;
    if corpus.len() < needed {
        return Err(format!(
            "the character corpus is {} characters, which is fewer than the {needed} a \
             {seq}-character window needs to sample from meaningfully — \
             the download is probably truncated",
            corpus.len()
        ));
    }
    Ok(corpus)
}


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
        assert_eq!(default_learning_rate(TrainingArchitecture::ResnetMini), 2.0e-2);
        assert_eq!(default_learning_rate(TrainingArchitecture::LstmChar), 2.0e-3);
        assert_eq!(default_learning_rate(TrainingArchitecture::GptMini), 3.0e-4);
        // And the founding value, which every pre-production recorded number
        // depends on.
        assert_eq!(default_learning_rate(TrainingArchitecture::Cnn), 1.0e-4);
    }
}
