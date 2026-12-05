//! Image and reconstruction workload adapters (`MnistWorkload<M>`, `AutoencoderWorkload`).

use super::{StepMetrics, TrainableWorkload, sync_training_device};
use crate::training::load_training_datasets::{DeterministicSampler, ImageCorpus};
use crate::training::models::{
    MNIST_PIXELS, MnistAutoencoder, MnistContrastiveClassifier, MnistConvolutionalClassifier,
    MnistGemmTowerClassifier, MnistMoeClassifier, MnistResidualClassifier, MnistUnetReconstructor,
    ResnetMiniClassifier,
};
use burn::module::AutodiffModule;
use burn::nn::loss::{CrossEntropyLoss, MseLoss, Reduction};
use burn::optim::GradientsParams;
use burn::prelude::*;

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

impl MnistLogits for ResnetMiniClassifier {
    fn logits(&self, pixels: Tensor<2>) -> Tensor<2> {
        let [batch, _] = pixels.dims();
        self.forward(pixels.reshape([batch, 1, 28, 28]))
    }
}

pub(crate) struct MnistWorkload<M: MnistLogits> {
    pub(crate) model: Option<M>,
    pub(crate) optimiser: burn::optim::ModuleOptimizer,
    pub(crate) corpus: ImageCorpus,
    pub(crate) sampler: DeterministicSampler,
    pub(crate) batch: usize,
    pub(crate) device: Device,
    pub(crate) loss: CrossEntropyLoss,
    pub(crate) probe_pixels: Tensor<2>,
    pub(crate) label: String,
    pub(crate) shape: Vec<(String, String)>,
}

impl<M: MnistLogits> TrainableWorkload for MnistWorkload<M> {
    fn train_step(&mut self, learning_rate: f64, readback: bool) -> Option<StepMetrics> {
        let indices = self.sampler.indices(self.batch, self.corpus.count);
        let (pixels, labels) = self.corpus.gather(&indices);

        let inputs = Tensor::<2>::from_data(
            TensorData::new(pixels, [self.batch, MNIST_PIXELS]),
            &self.device,
        );
        let targets =
            Tensor::<1, Int>::from_data(TensorData::new(labels, [self.batch]), &self.device);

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

// ------------------------------------------------------------ autoencoder

/// The autoencoder's step, which shares nothing with the classifiers.
///
/// Its target **is** its input, so no labels are gathered; its loss is a mean
/// squared error rather than a cross-entropy, so no softmax appears anywhere in
/// the forward or the backward graph. That is the whole reason it is in the
/// repertoire, and it is why it gets its own workload rather than another
/// `MnistLogits` implementation.
/// Shared forward surface for MSE reconstruction models (`autoencoder` and `unet_tiny`).
pub trait MnistReconstruction: AutodiffModule {
    fn reconstruct(&self, pixels: Tensor<2>) -> Tensor<2>;
}

impl MnistReconstruction for MnistAutoencoder {
    fn reconstruct(&self, pixels: Tensor<2>) -> Tensor<2> {
        self.forward(pixels)
    }
}

impl MnistReconstruction for MnistUnetReconstructor {
    fn reconstruct(&self, pixels: Tensor<2>) -> Tensor<2> {
        self.forward(pixels)
    }
}

pub(crate) struct AutoencoderWorkload<M: MnistReconstruction> {
    pub(crate) model: Option<M>,
    pub(crate) optimiser: burn::optim::ModuleOptimizer,
    pub(crate) corpus: ImageCorpus,
    pub(crate) sampler: DeterministicSampler,
    pub(crate) batch: usize,
    pub(crate) device: Device,
    pub(crate) probe_pixels: Tensor<2>,
    pub(crate) label: String,
    pub(crate) shape: Vec<(String, String)>,
}

impl<M: MnistReconstruction> TrainableWorkload for AutoencoderWorkload<M> {
    fn train_step(&mut self, learning_rate: f64, readback: bool) -> Option<StepMetrics> {
        let indices = self.sampler.indices(self.batch, self.corpus.count);
        let (pixels, _labels) = self.corpus.gather(&indices);
        let inputs = Tensor::<2>::from_data(
            TensorData::new(pixels, [self.batch, MNIST_PIXELS]),
            &self.device,
        );

        let model = self.model.take().expect("model is only absent mid-step");
        let reconstruction = model.reconstruct(inputs.clone());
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
        let out = frozen.reconstruct(self.probe_pixels.clone());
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
