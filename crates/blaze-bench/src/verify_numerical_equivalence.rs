//! Proving a faster plan is still the same computation.
//!
//! # Why this exists at all
//!
//! Fusion changes *where intermediate values live*, not what is computed. A
//! fused kernel may keep a value in a register where an unfused one rounds it
//! into memory, so outputs can differ by roughly 1e-6 relative in f32. That
//! difference has no preferred direction — change the seed and it flips sign.
//!
//! Which means byte equality is the **wrong** bar, and would reject correct
//! plans. What we need to catch is the other thing: a plan that is faster
//! because it is doing something different, or because it has hit a genuine
//! bug in Burn's fusion engine. Those show up as differences orders of
//! magnitude larger than rounding, or as NaN, or as a changed prediction.
//!
//! # Why it uses a real dataset
//!
//! Not because the values matter for speed — they do not, and the timing runs
//! use random tensors for exactly that reason. They matter because a *check*
//! needs inputs with realistic dynamic range. Random uniform tensors have a
//! narrow, well-conditioned distribution; real image data has near-zero
//! backgrounds, saturated strokes, and the kind of range that makes a
//! numerically fragile kernel actually misbehave. A check on well-conditioned
//! synthetic input passes when it should have failed.
//!
//! The fingerprint below is deliberately coarse-grained rather than a full
//! tensor dump: what has to survive across processes is a small set of numbers
//! that changes if the maths changed and does not change if only the rounding
//! did.

use crate::networks::MultiLayerPerceptronShape;
use burn::prelude::*;
use burn::tensor::Distribution;

/// A compact summary of one forward pass, comparable across processes.
///
/// Each field catches a different kind of divergence, which is why there are
/// several rather than one checksum: a single hash would tell us *that*
/// something differed while telling us nothing about whether it was rounding
/// or a broken kernel.
#[derive(Debug, Clone)]
pub struct OutputFingerprint {
    /// Sum of all logits. Moves with any change, including pure rounding.
    pub sum: f64,
    /// Mean absolute logit. Insensitive to sign cancellation, so it catches
    /// changes that happen to leave the sum intact.
    pub mean_abs: f64,
    /// Largest absolute logit. A fused kernel that overflows or loses a term
    /// moves this long before it moves the mean.
    pub max_abs: f64,
    /// Predicted class per sample. This is the field that matters: rounding
    /// must never change it, so any difference here is a real defect rather
    /// than a tolerance question.
    pub predictions: Vec<i64>,
    /// Whether every value was finite. A NaN here means the plan is not merely
    /// different, it is broken.
    pub all_finite: bool,
}

impl OutputFingerprint {
    /// Compare against a reference, with a relative tolerance that admits
    /// rounding and rejects everything else.
    ///
    /// Predictions are compared exactly and deliberately: they are the
    /// application-level output, and a plan that changes them has changed the
    /// answer, not the arithmetic.
    pub fn agrees_with(&self, reference: &OutputFingerprint, rtol: f64) -> EquivalenceVerdict {
        if !self.all_finite || !reference.all_finite {
            return EquivalenceVerdict::Broken("non-finite values present".into());
        }
        if self.predictions != reference.predictions {
            let changed = self
                .predictions
                .iter()
                .zip(&reference.predictions)
                .filter(|(a, b)| a != b)
                .count();
            return EquivalenceVerdict::Broken(format!(
                "{changed} of {} predictions changed — the plan changed the answer",
                self.predictions.len()
            ));
        }

        let rel = |a: f64, b: f64| {
            let scale = a.abs().max(b.abs()).max(1e-12);
            (a - b).abs() / scale
        };
        let worst = rel(self.sum, reference.sum)
            .max(rel(self.mean_abs, reference.mean_abs))
            .max(rel(self.max_abs, reference.max_abs));

        if worst <= rtol {
            EquivalenceVerdict::Equivalent { worst_relative: worst }
        } else {
            EquivalenceVerdict::Diverged { worst_relative: worst }
        }
    }
}

#[derive(Debug, Clone)]
pub enum EquivalenceVerdict {
    /// Differences are consistent with reordered floating-point rounding.
    Equivalent { worst_relative: f64 },
    /// Differences too large to be rounding. Not necessarily a Burn bug, but
    /// it is not a free lunch either, and the plan cannot be accepted on
    /// timing alone.
    Diverged { worst_relative: f64 },
    /// NaN, or a changed prediction. The plan is unusable.
    Broken(String),
}

/// Where the check's input came from. Recorded and printed, because a check
/// that silently fell back to synthetic input is a check that proved less than
/// it appears to.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum InputSource {
    Mnist,
    SyntheticFallback,
}

impl InputSource {
    pub fn describe(&self) -> &'static str {
        match self {
            InputSource::Mnist => "MNIST (real images)",
            InputSource::SyntheticFallback => "SYNTHETIC — MNIST unavailable, check is weaker",
        }
    }
}

/// Build the check's input batch.
///
/// Falls back to a deterministic synthetic batch if MNIST cannot be loaded, so
/// the rig still runs without network access — but the fallback is reported
/// rather than hidden, since a numerical check on well-conditioned synthetic
/// data is a materially weaker claim.
pub fn load_check_batch(
    batch: usize,
    features: usize,
    device: &Device,
) -> (Tensor<2>, InputSource) {
    match try_load_mnist(batch, features, device) {
        Some(t) => (t, InputSource::Mnist),
        None => {
            // Fixed seed so the fallback is at least reproducible across runs.
            device.seed(0x5EED_1234);
            (
                Tensor::<2>::random([batch, features], Distribution::Default, device),
                InputSource::SyntheticFallback,
            )
        }
    }
}

#[cfg(feature = "mnist")]
fn try_load_mnist(batch: usize, features: usize, device: &Device) -> Option<Tensor<2>> {
    use burn::data::dataset::Dataset;
    use burn::data::dataset::vision::MnistDataset;

    let dataset = MnistDataset::test();
    let mut values: Vec<f32> = Vec::with_capacity(batch * features);
    for i in 0..batch {
        let item = dataset.get(i)?;
        // MNIST images are 28x28 = 784 greyscale values. Normalised to the
        // usual [0,1] range; the exact normalisation is irrelevant to the
        // check so long as it is identical across the plans being compared.
        for row in item.image.iter() {
            for v in row.iter() {
                values.push(*v as f32 / 255.0);
            }
        }
    }
    values.resize(batch * features, 0.0);
    Some(Tensor::<2>::from_floats(values.as_slice(), device).reshape([batch, features]))
}

#[cfg(not(feature = "mnist"))]
fn try_load_mnist(_batch: usize, _features: usize, _device: &Device) -> Option<Tensor<2>> {
    None
}

/// Fingerprint a flat output buffer.
///
/// Network-agnostic on purpose: the check has to work on every architecture,
/// and the thing being compared is the *numbers a plan produces*, not the
/// shape of the model that produced them. `row_len` is the length of one
/// logical row — the last dimension — so that per-row argmax means something.
pub fn fingerprint_values(values: &[f32], row_len: usize) -> OutputFingerprint {
    let mut sum = 0.0f64;
    let mut abs_sum = 0.0f64;
    let mut max_abs = 0.0f64;
    let mut all_finite = true;

    for v in values {
        let v = *v as f64;
        if !v.is_finite() {
            all_finite = false;
            continue;
        }
        sum += v;
        abs_sum += v.abs();
        if v.abs() > max_abs {
            max_abs = v.abs();
        }
    }

    // Per-row argmax. This is the application-visible output — the thing a
    // user would actually act on — so it is compared exactly rather than with
    // a tolerance. Rounding must never move it; if it does, the plan changed
    // the answer rather than the arithmetic.
    let row_len = row_len.max(1);
    let mut predictions = Vec::with_capacity(values.len() / row_len);
    for row in values.chunks(row_len) {
        let mut best = 0usize;
        for (i, v) in row.iter().enumerate() {
            if v > &row[best] {
                best = i;
            }
        }
        predictions.push(best as i64);
    }

    OutputFingerprint {
        sum,
        mean_abs: abs_sum / values.len().max(1) as f64,
        max_abs,
        predictions,
        all_finite,
    }
}

/// Run the network once on the check batch and fingerprint the output.
///
/// The device is seeded before the model is built so that weights are
/// identical across processes. Without that, two runs would differ because
/// they are different networks, and the check would be measuring nothing.
pub fn fingerprint_forward_pass(
    shape: &MultiLayerPerceptronShape,
    batch: usize,
    weight_seed: u64,
    device: &Device,
) -> (OutputFingerprint, InputSource) {
    device.seed(weight_seed);
    let model = shape.init(device);

    let (input, source) = load_check_batch(batch, shape.input_features, device);
    let logits = model.forward(input);

    let [rows, classes] = logits.dims();
    let data = logits.into_data();
    let values: Vec<f32> = data.iter::<f32>().collect();

    let mut sum = 0.0f64;
    let mut abs_sum = 0.0f64;
    let mut max_abs = 0.0f64;
    let mut all_finite = true;
    for v in &values {
        let v = *v as f64;
        if !v.is_finite() {
            all_finite = false;
            continue;
        }
        sum += v;
        abs_sum += v.abs();
        if v.abs() > max_abs {
            max_abs = v.abs();
        }
    }

    let mut predictions = Vec::with_capacity(rows);
    for r in 0..rows {
        let row = &values[r * classes..(r + 1) * classes];
        let mut best = 0usize;
        for (c, v) in row.iter().enumerate() {
            if v > &row[best] {
                best = c;
            }
        }
        predictions.push(best as i64);
    }

    let n = values.len().max(1) as f64;
    (
        OutputFingerprint {
            sum,
            mean_abs: abs_sum / n,
            max_abs,
            predictions,
            all_finite,
        },
        source,
    )
}
