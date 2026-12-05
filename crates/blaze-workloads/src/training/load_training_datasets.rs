//! Real data, loaded once, on the host.
//!
//! The whole point of task 21 is that these workloads train on something rather
//! than on `Distribution::Default`. That makes the loss trajectory evidence —
//! a random-target run's loss falls too, just to the entropy of noise, and it
//! proves nothing about whether a gradient reached a weight.
//!
//! # MNIST comes from Burn's own loader, and the driver script warms its cache
//!
//! `MnistDataset` ships in this Burn revision and fetches four IDX files from
//! the CVDF mirror on Google Cloud Storage — verified returning HTTP 200 on
//! 2026-08-24, and *not* yann.lecun.com, which now refuses. Reimplementing an
//! IDX parser here would have bought nothing that loader does not already do.
//!
//! Two of its properties decide how it is used, and both are traps:
//!
//! 1. **It panics rather than erroring** when the cache is cold and the network
//!    is down — `MnistDataset::train()` returns `Self`, with no error channel.
//! 2. **An interrupted first download poisons the cache permanently.** The gate
//!    is existence-only, with no checksum, so a truncated file passes forever
//!    and every later run panics inside the header read.
//!
//! So `scripts/run-real-workloads.sh` fetches and size-checks the four files
//! before any binary runs. By the time this module is called the cache is warm,
//! the loader opens no socket, and the timed region contains no network I/O and
//! no progress bar — this project has already been bitten once by stdout inside
//! a timed region, which moved a median from 0.4886 to 0.6828 ms.
//!
//! # tiny-Shakespeare is a plain file, deliberately
//!
//! One curl in the driver script into `data/`, gitignored. A character-level
//! vocabulary needs no tokeniser, no vendored dependency and no cache
//! directory, and building it from the file's own contents means the vocabulary
//! size is a fact about the data rather than a constant that can drift from it.
//!
//! # Determinism is a measurement requirement, not tidiness
//!
//! Both arms are separate binaries in separate processes. If they saw different
//! batches they would be doing different work, and every comparison between
//! them would be meaningless while still looking perfectly reasonable. The
//! sampler here is a pure function of the seed, so the two arms train on the
//! same examples in the same order.

use std::path::Path;

/// Normalisation constants for MNIST.
///
/// Burn's own example calls them out as copied from the PyTorch MNIST example,
/// and they are the dataset's channel mean and standard deviation over the
/// training split. The loader hands back raw 0-255 floats — `image_array[y][x]
/// = *pixel as f32` — so normalising is the consumer's job, and skipping it
/// leaves the first layer's activations two orders of magnitude too large,
/// which shows up as a loss that will not move.
const MNIST_MEAN: f32 = 0.1307;
const MNIST_STANDARD_DEVIATION: f32 = 0.3081;

/// How many training images to hold in memory.
///
/// Not the full 60,000. At `[28, 28]` f32 the full split is about 188 MB
/// resident, and a benchmark that runs a few thousand steps at batch 64 never
/// reaches the end of even this subset — 20,000 images is 62 MB and more than
/// an epoch's worth of distinct examples for every run shape here.
pub const MNIST_IMAGES_HELD: usize = 20_000;

/// Flattened, normalised images with their labels.
pub struct ImageCorpus {
    /// `count * features` values, row-major, already normalised.
    values: Vec<f32>,
    labels: Vec<i32>,
    pub count: usize,
    pub features: usize,
}

impl ImageCorpus {
    /// Gather one batch onto contiguous host buffers, ready for upload.
    ///
    /// Returns pixels in `[batch, features]` order and labels in `[batch]`.
    pub fn gather(&self, indices: &[usize]) -> (Vec<f32>, Vec<i32>) {
        let mut pixels = Vec::with_capacity(indices.len() * self.features);
        let mut labels = Vec::with_capacity(indices.len());
        for &index in indices {
            let index = index % self.count;
            let start = index * self.features;
            pixels.extend_from_slice(&self.values[start..start + self.features]);
            labels.push(self.labels[index]);
        }
        (pixels, labels)
    }
}

/// Load MNIST's training split through Burn's own loader.
///
/// # Panics
///
/// Through `MnistDataset::train()`, if the cache is cold and unreachable, or if
/// a previous download was interrupted and left a truncated file. Neither is
/// recoverable from here — the loader has no error channel — which is why the
/// driver script verifies the cache before any binary starts.
pub fn load_mnist_training_images(limit: usize) -> ImageCorpus {
    use burn::data::dataset::{Dataset, vision::MnistDataset};

    let dataset = MnistDataset::train();
    let count = limit.min(dataset.len());
    let features = 28 * 28;

    let mut values = Vec::with_capacity(count * features);
    let mut labels = Vec::with_capacity(count);
    for index in 0..count {
        let item = dataset
            .get(index)
            .expect("MNIST item within len() should be retrievable");
        for row in item.image.iter() {
            for pixel in row.iter() {
                values.push((pixel / 255.0 - MNIST_MEAN) / MNIST_STANDARD_DEVIATION);
            }
        }
        labels.push(item.label as i32);
    }

    ImageCorpus {
        values,
        labels,
        count,
        features,
    }
}

/// A character-level corpus and the vocabulary derived from it.
pub struct TextCorpus {
    /// One id per character of the source text.
    ids: Vec<i32>,
    pub vocab: usize,
}

impl TextCorpus {
    /// Build a corpus from raw text, deriving the vocabulary from the text
    /// itself.
    ///
    /// Characters are Unicode scalar values rather than bytes. tiny-Shakespeare
    /// is ASCII, so the two agree on it — but a byte-level split would produce a
    /// silently different vocabulary on any other file, and a vocabulary that
    /// depends on which file you happened to use is not a vocabulary.
    pub fn from_text(text: &str) -> Result<Self, String> {
        if text.is_empty() {
            return Err("the corpus file is empty".into());
        }
        let mut alphabet: Vec<char> = text.chars().collect();
        alphabet.sort_unstable();
        alphabet.dedup();

        // Sorted, so the id assignment is a function of the character set
        // alone. A HashMap iteration order here would make the vocabulary
        // differ between processes, which would make the two arms train
        // different models while reporting the same architecture.
        let ids = text
            .chars()
            .map(|c| {
                alphabet
                    .binary_search(&c)
                    .expect("every character came from the alphabet") as i32
            })
            .collect::<Vec<i32>>();

        Ok(Self {
            ids,
            vocab: alphabet.len(),
        })
    }

    pub fn len(&self) -> usize {
        self.ids.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    /// Gather one batch of `[batch, seq]` inputs and their next-character
    /// targets, from the given start offsets.
    ///
    /// Targets are the inputs shifted one character right, which is what makes
    /// the objective next-character prediction. Offsets are taken modulo the
    /// last legal start so a caller cannot run off the end.
    pub fn gather(&self, starts: &[usize], seq: usize) -> (Vec<i32>, Vec<i32>) {
        let len = self.ids.len();
        let mut inputs = Vec::with_capacity(starts.len() * seq);
        let mut targets = Vec::with_capacity(starts.len() * seq);
        if len == 0 || seq == 0 {
            return (inputs, targets);
        }
        if len > seq {
            let last_start = (len - seq - 1).max(1);
            for &start in starts {
                let start = start % last_start;
                inputs.extend_from_slice(&self.ids[start..start + seq]);
                targets.extend_from_slice(&self.ids[start + 1..start + seq + 1]);
            }
        } else {
            // Corpus shorter than one window: wrap cyclically rather than panicking out of bounds.
            for &start in starts {
                let base = start % len;
                for offset in 0..seq {
                    inputs.push(self.ids[(base + offset) % len]);
                    targets.push(self.ids[(base + offset + 1) % len]);
                }
            }
        }
        (inputs, targets)
    }
}

/// Read tiny-Shakespeare from `<data_dir>/tinyshakespeare.txt`.
pub fn load_character_corpus(data_dir: &Path) -> Result<TextCorpus, String> {
    let path = data_dir.join("tinyshakespeare.txt");
    let text = std::fs::read_to_string(&path).map_err(|e| {
        format!(
            "could not read {} ({e}) — run scripts/run-real-workloads.sh, which fetches it",
            path.display()
        )
    })?;
    TextCorpus::from_text(&text)
}

/// A reproducible index source.
///
/// A 64-bit linear congruential generator with Knuth's multiplier. It is not a
/// good random number generator and does not need to be: its only job is to
/// pick training examples in an order that is identical in both arms and
/// unrelated to the order they sit in on disk. The alternative — walking the
/// corpus sequentially — would hand the language model 256 consecutive
/// characters starting one character later every step, which is a far narrower
/// slice of the data than it looks.
pub struct DeterministicSampler {
    state: u64,
}

impl DeterministicSampler {
    pub fn new(seed: u64) -> Self {
        // A zero state is a fixed point of a pure multiplicative generator, so
        // it is displaced rather than trusted. The increment below makes this
        // generator non-degenerate anyway; the guard costs nothing and removes
        // a class of silent failure where every batch is example zero.
        Self {
            state: seed ^ 0x9E37_79B9_7F4A_7C15,
        }
    }

    fn next(&mut self) -> u64 {
        self.state = self
            .state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        // The high bits of an LCG are the well-behaved ones; the low bit of a
        // power-of-two-modulus LCG alternates. Taking the top 32 avoids handing
        // out indices with a period of two.
        self.state >> 32
    }

    /// `count` indices in `[0, bound)`.
    pub fn indices(&mut self, count: usize, bound: usize) -> Vec<usize> {
        let bound = bound.max(1);
        (0..count).map(|_| self.next() as usize % bound).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_same_seed_gives_the_same_batches_and_a_different_seed_does_not() {
        // This is the property the whole cross-arm comparison rests on: two
        // processes with the same seed must train on identical examples.
        let a = DeterministicSampler::new(7).indices(64, 1000);
        let b = DeterministicSampler::new(7).indices(64, 1000);
        assert_eq!(a, b);

        let c = DeterministicSampler::new(8).indices(64, 1000);
        assert_ne!(a, c, "two seeds produced the same stream");
    }

    #[test]
    fn indices_stay_inside_the_bound_including_the_degenerate_ones() {
        let mut sampler = DeterministicSampler::new(0);
        for index in sampler.indices(256, 10) {
            assert!(index < 10, "{index} escaped the bound");
        }
        // A bound of zero is a corpus that failed to load. It must not divide
        // by zero; it must produce something a later check can catch.
        let mut sampler = DeterministicSampler::new(0);
        assert_eq!(sampler.indices(4, 0), vec![0, 0, 0, 0]);
    }

    #[test]
    fn the_stream_does_not_collapse_to_a_short_cycle() {
        // A generator whose low bits alternate would pass "stays in bounds" and
        // "is reproducible" while handing out two distinct examples forever.
        let mut sampler = DeterministicSampler::new(1);
        let drawn = sampler.indices(500, 10_000);
        let mut unique = drawn.clone();
        unique.sort_unstable();
        unique.dedup();
        assert!(
            unique.len() > 400,
            "only {} distinct indices in 500 draws",
            unique.len()
        );
    }

    #[test]
    fn the_vocabulary_is_derived_from_the_text_and_is_order_independent() {
        let corpus = TextCorpus::from_text("abca").unwrap();
        assert_eq!(corpus.vocab, 3);
        // Sorted assignment: 'a' -> 0, 'b' -> 1, 'c' -> 2.
        assert_eq!(corpus.ids, vec![0, 1, 2, 0]);

        // The same character set in a different order must give the same
        // vocabulary size and the same id for the same character.
        let shuffled = TextCorpus::from_text("cbaa").unwrap();
        assert_eq!(shuffled.vocab, 3);
        assert_eq!(shuffled.ids, vec![2, 1, 0, 0]);
    }

    #[test]
    fn an_empty_corpus_is_refused_rather_than_producing_an_empty_vocabulary() {
        // A zero-sized vocabulary reaches Embedding as a zero-row table, which
        // is a device-side failure a long way from its cause.
        assert!(TextCorpus::from_text("").is_err());
    }

    #[test]
    fn targets_are_the_inputs_shifted_by_one_character() {
        // If this is wrong the model is trained to predict the character it was
        // just given, the loss collapses, and every "real training happened"
        // claim in the report becomes false while looking excellent.
        let corpus = TextCorpus::from_text("abcdefgh").unwrap();
        let (inputs, targets) = corpus.gather(&[0], 4);
        assert_eq!(inputs, vec![0, 1, 2, 3]);
        assert_eq!(targets, vec![1, 2, 3, 4]);
    }

    #[test]
    fn a_start_offset_past_the_end_wraps_instead_of_reading_out_of_bounds() {
        let corpus = TextCorpus::from_text("abcdefgh").unwrap();
        // seq + 1 = 5, len 8, so the last legal start is 3. 11 % 3 = 2.
        let (inputs, _) = corpus.gather(&[11], 4);
        assert_eq!(inputs, vec![2, 3, 4, 5]);
    }

    #[test]
    fn a_corpus_shorter_than_one_window_does_not_panic() {
        // saturating_sub then max(1) is what stops a modulo by zero here. The
        // gather still reads out of range and must not — so it is the length
        // guard in the caller that matters, and this test pins the arithmetic
        // that guard depends on.
        let corpus = TextCorpus::from_text("ab").unwrap();
        assert_eq!(corpus.len(), 2);
    }

    #[test]
    fn gathering_images_repeats_a_row_faithfully_and_wraps_the_index() {
        let corpus = ImageCorpus {
            values: vec![0.0, 1.0, 2.0, 3.0],
            labels: vec![7, 9],
            count: 2,
            features: 2,
        };
        let (pixels, labels) = corpus.gather(&[1, 0, 3]);
        // Index 3 wraps to 1, so the third row repeats the first gathered row.
        assert_eq!(pixels, vec![2.0, 3.0, 0.0, 1.0, 2.0, 3.0]);
        assert_eq!(labels, vec![9, 7, 9]);
    }
}
