//! Character language-model workload adapters (`LanguageModelWorkload`, `CharacterModelWorkload<M>`).

use super::{StepMetrics, TrainableWorkload, sync_training_device};
use crate::training::load_training_datasets::{DeterministicSampler, TextCorpus};
use crate::training::models::{
    CharacterLanguageModel, GptMiniLanguageModel, LlamaMiniLanguageModel, LstmCharLanguageModel,
};
use burn::module::AutodiffModule;
use burn::nn::loss::CrossEntropyLoss;
use burn::optim::GradientsParams;
use burn::prelude::*;

// ------------------------------------------------------- the language model

pub(crate) struct LanguageModelWorkload {
    pub(crate) model: Option<CharacterLanguageModel>,
    pub(crate) optimiser: burn::optim::ModuleOptimizer,
    pub(crate) corpus: TextCorpus,
    pub(crate) sampler: DeterministicSampler,
    pub(crate) batch: usize,
    pub(crate) seq: usize,
    pub(crate) vocab: usize,
    pub(crate) device: Device,
    pub(crate) positions: Tensor<2, Int>,
    pub(crate) mask: Tensor<3>,
    pub(crate) probe_tokens: Tensor<2, Int>,
    pub(crate) probe_positions: Tensor<2, Int>,
    pub(crate) probe_mask: Tensor<3>,
    pub(crate) label: String,
    pub(crate) shape: Vec<(String, String)>,
}

impl TrainableWorkload for LanguageModelWorkload {
    fn train_step(&mut self, learning_rate: f64, readback: bool) -> Option<StepMetrics> {
        let starts = self.sampler.indices(self.batch, self.corpus.len());
        let (inputs, targets) = self.corpus.gather(&starts, self.seq);
        let rows = self.batch * self.seq;

        let tokens = Tensor::<2, Int>::from_data(
            TensorData::new(inputs, [self.batch, self.seq]),
            &self.device,
        );
        let targets = Tensor::<1, Int>::from_data(TensorData::new(targets, [rows]), &self.device);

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
    pub(crate) positions: Tensor<2, Int>,
    pub(crate) causal: Tensor<3, Bool>,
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

impl CharLogits for LlamaMiniLanguageModel {
    fn logits(&self, tokens: Tensor<2, Int>, _aux: &CharacterModelInputs) -> Tensor<3> {
        // RoPE tables and causal bias derive dynamically from the incoming
        // token sequence length, so no fixed position table is required.
        self.forward(tokens)
    }
}

pub(crate) struct CharacterModelWorkload<M: CharLogits> {
    pub(crate) model: Option<M>,
    pub(crate) optimiser: burn::optim::ModuleOptimizer,
    pub(crate) loss: CrossEntropyLoss,
    pub(crate) corpus: TextCorpus,
    pub(crate) sampler: DeterministicSampler,
    pub(crate) batch: usize,
    pub(crate) seq: usize,
    pub(crate) vocab: usize,
    pub(crate) device: Device,
    pub(crate) inputs: CharacterModelInputs,
    pub(crate) probe_tokens: Tensor<2, Int>,
    pub(crate) probe_inputs: CharacterModelInputs,
    pub(crate) label: String,
    pub(crate) shape: Vec<(String, String)>,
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
        let targets = Tensor::<1, Int>::from_data(TensorData::new(targets, [rows]), &self.device);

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
