//! Everything the flame engine learns from the corpus before it draws a single
//! frame: the jump graph the video-texture walk may teleport along, and the six
//! eigenflames that are added to every displayed frame so no frame is ever a raw
//! corpus frame.
//!
//! Both are ported from `design/flame/flame-lab.html`, which is the spec.
//!
//! **The two things that look like sloppiness and are not.** The distance function,
//! the Gram matrix and the component-amplitude projection all stride by two cells,
//! while the component accumulation strides by one. And the eigen coefficients carry
//! a division by seven that no comment in the lab explains. Both are calibration:
//! the 1.35 jump threshold and the 0.45 eigen amplitude were tuned by eye against
//! these exact sums, so tidying either one changes the approved result. They are
//! transcribed rather than corrected.
//!
//! **Cost.** About 12M multiply-adds for the Gram matrix and 12M absolute
//! differences for the distance matrix. Measured end to end, including reading the
//! asset and warming a flame, at 20ms in release and 240ms unoptimised. That is why
//! it happens once per process behind a `OnceLock` rather than per flame: two flames
//! are on screen at once, and the second one gets the model for nothing.

use crate::flame::load_flame_corpus::{CORPUS_CELLS, FlameCorpus, load_bundled_corpus};
use crate::flame::sample_flame_noise::hash_unit;
use std::sync::OnceLock;

/// How many eigenflames the field carries. Six was chosen in the lab: fewer reads as
/// one breathing mode, more starts inventing shapes the references never showed.
pub const COMPONENT_COUNT: usize = 6;

/// Candidates kept per frame. The walk picks uniformly among those that survive the
/// source filter, so this is the width of the choice rather than a ranking depth.
const JUMP_CANDIDATES: usize = 8;

/// A jump target must resemble the frame it replaces at least this well, relative to
/// the median distance a natural successor sits at. Rank-only neighbours, with no
/// absolute bar, produced the visible teleporting that v10 was rejected for.
const JUMP_SIMILARITY_FACTOR: f64 = 1.35;

/// Power-iteration sweeps per component. Thirty is the lab's number and is far past
/// convergence for this corpus.
const POWER_ITERATIONS: usize = 30;

pub struct FlameCorpusModel {
    pub corpus: FlameCorpus,
    /// Per frame, the frames the walk may jump to instead of the natural successor.
    pub jumps: Vec<Vec<u16>>,
    /// Six unit-length eigenflames over the corpus, each `CORPUS_CELLS` long.
    pub components: Vec<Vec<f32>>,
    /// Per component, the amplitude its coefficient walk is scaled by.
    pub component_amplitude: [f32; COMPONENT_COUNT],
    /// The absolute distance a jump target had to beat. Kept for the tests, which
    /// check the graph against it rather than trusting the construction.
    #[allow(dead_code, reason = "the graph's own tests check every jump against it")]
    pub jump_threshold: f64,
}

static SHARED: OnceLock<FlameCorpusModel> = OnceLock::new();

/// The model, built on first use and shared by every flame in the process. Two
/// flames are on screen at once and the build is the expensive part of the engine,
/// so sharing it is what makes the rail mini-mark free.
pub fn shared_model() -> &'static FlameCorpusModel {
    SHARED.get_or_init(build_model)
}

fn build_model() -> FlameCorpusModel {
    let corpus = load_bundled_corpus();
    let (jumps, jump_threshold) = build_jump_graph(&corpus);
    let (components, component_amplitude) = build_eigenflames(&corpus);
    FlameCorpusModel { corpus, jumps, components, component_amplitude, jump_threshold }
}

/// Stride-two absolute difference between two frames. The stride halves the cost and
/// is part of the calibration, as the module note says.
///
/// The subtraction happens in f64, which is not a detail. Doing it in f32 and
/// widening afterwards moves the result by about one part in ten million, and that
/// was enough to swap two equally-distant candidates in one frame's jump list against
/// the lab's own ordering. The graph is a ranking, so a rounding difference is a
/// different graph.
fn frame_distance(a: &[f32], b: &[f32]) -> f64 {
    let mut sum = 0.0_f64;
    let mut k = 0;
    while k < CORPUS_CELLS {
        sum += (f64::from(a[k]) - f64::from(b[k])).abs();
        k += 2;
    }
    sum
}

fn build_jump_graph(corpus: &FlameCorpus) -> (Vec<Vec<u16>>, f64) {
    let m = corpus.len();

    // The lab recomputes each distance inside the candidate loop. The matrix holds
    // the same numbers for half the work, because the distance is symmetric.
    let mut distance = vec![0.0_f64; m * m];
    for i in 0..m {
        for j in (i + 1)..m {
            let d = frame_distance(&corpus.frames[i], &corpus.frames[j]);
            distance[i * m + j] = d;
            distance[j * m + i] = d;
        }
    }

    let mut natural: Vec<f64> =
        (0..m).map(|i| distance[i * m + corpus.natural_next[i]]).collect();
    natural.sort_by(|a, b| a.partial_cmp(b).expect("distances are finite"));
    let threshold = natural[m / 2] * JUMP_SIMILARITY_FACTOR;

    let mut jumps = Vec::with_capacity(m);
    for i in 0..m {
        let target = corpus.natural_next[i];
        let mut candidates: Vec<(f64, u16)> = (0..m)
            .filter(|j| *j != i)
            .map(|j| (distance[target * m + j], j as u16))
            .filter(|(d, _)| *d <= threshold)
            .collect();
        // Stable, so equal distances keep ascending frame order, as in the lab.
        candidates.sort_by(|a, b| a.0.partial_cmp(&b.0).expect("distances are finite"));
        candidates.truncate(JUMP_CANDIDATES);
        jumps.push(candidates.into_iter().map(|(_, j)| j).collect());
    }
    (jumps, threshold)
}

/// PCA over the corpus by power iteration on the Gram matrix.
///
/// The Gram route is what makes this affordable: the covariance matrix is 2128 by
/// 2128, while the Gram matrix is 149 by 149, and their non-zero eigenvalues are the
/// same. Each corpus-space eigenvector is projected back into cell space at the end.
///
/// The f32 and f64 mix mirrors the lab exactly. JavaScript accumulates into `Float32Array`
/// in some places and into plain numbers in others, and the two round differently.
fn build_eigenflames(corpus: &FlameCorpus) -> (Vec<Vec<f32>>, [f32; COMPONENT_COUNT]) {
    let m = corpus.len();

    let mut mean = vec![0.0_f32; CORPUS_CELLS];
    for grid in &corpus.frames {
        for k in 0..CORPUS_CELLS {
            mean[k] = (f64::from(mean[k]) + f64::from(grid[k]) / m as f64) as f32;
        }
    }
    let centred: Vec<Vec<f32>> = corpus
        .frames
        .iter()
        .map(|g| (0..CORPUS_CELLS).map(|k| g[k] - mean[k]).collect())
        .collect();

    let mut gram = vec![0.0_f32; m * m];
    for i in 0..m {
        for j in i..m {
            let (a, b) = (&centred[i], &centred[j]);
            let mut sum = 0.0_f64;
            let mut k = 0;
            while k < CORPUS_CELLS {
                sum += f64::from(a[k]) * f64::from(b[k]);
                k += 2;
            }
            gram[i * m + j] = sum as f32;
            gram[j * m + i] = sum as f32;
        }
    }

    let mut eigenvectors: Vec<Vec<f32>> = Vec::new();
    let mut components: Vec<Vec<f32>> = Vec::new();
    let mut amplitude = [0.0_f32; COMPONENT_COUNT];

    for (c, amplitude_of_component) in amplitude.iter_mut().enumerate() {
        // A hashed start rather than a random one, so the basis is the same on every
        // run and the flame is reproducible frame for frame.
        let mut w: Vec<f32> =
            (0..m).map(|i| (f64::from(hash_unit(i as f64, c as f64, 7.0)) - 0.5) as f32).collect();

        for _ in 0..POWER_ITERATIONS {
            let mut next: Vec<f32> = (0..m)
                .map(|i| {
                    let mut sum = 0.0_f64;
                    for j in 0..m {
                        sum += f64::from(gram[i * m + j]) * f64::from(w[j]);
                    }
                    sum as f32
                })
                .collect();
            // Deflate against every component already found, which is what makes
            // this an ordered basis rather than six copies of the dominant mode.
            for used in &eigenvectors {
                let mut dot = 0.0_f64;
                for i in 0..m {
                    dot += f64::from(next[i]) * f64::from(used[i]);
                }
                for i in 0..m {
                    next[i] = (f64::from(next[i]) - dot * f64::from(used[i])) as f32;
                }
            }
            let mut norm = 0.0_f64;
            for v in &next {
                norm += f64::from(*v) * f64::from(*v);
            }
            let norm = norm.sqrt();
            let norm = if norm == 0.0 { 1.0 } else { norm };
            for v in &mut next {
                *v = (f64::from(*v) / norm) as f32;
            }
            w = next;
        }

        // Back into cell space, then to unit length. This accumulation is f32 in the
        // lab, rounding on every frame, so it is f32 here.
        let mut component = vec![0.0_f32; CORPUS_CELLS];
        for i in 0..m {
            let wi = f64::from(w[i]);
            let xi = &centred[i];
            for k in 0..CORPUS_CELLS {
                component[k] = (f64::from(component[k]) + wi * f64::from(xi[k])) as f32;
            }
        }
        let mut norm = 0.0_f64;
        for v in &component {
            norm += f64::from(*v) * f64::from(*v);
        }
        let norm = norm.sqrt();
        let norm = if norm == 0.0 { 1.0 } else { norm };
        for v in &mut component {
            *v = (f64::from(*v) / norm) as f32;
        }

        // The amplitude is the widest projection any corpus frame has onto this
        // component, doubled and then taken at 55%. It is a scale for the
        // coefficient walk, not a statistic anybody reads.
        let mut widest = 0.0_f64;
        for xi in &centred {
            let mut s = 0.0_f64;
            let mut k = 0;
            while k < CORPUS_CELLS {
                s += f64::from(xi[k]) * f64::from(component[k]);
                k += 2;
            }
            widest = widest.max((s * 2.0).abs());
        }
        *amplitude_of_component = (widest * 0.55) as f32;

        eigenvectors.push(w);
        components.push(component);
    }

    (components, amplitude)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_jump_threshold_and_component_amplitudes_match_the_lab_page() {
        // Dumped from design/flame/flame-lab.html's own precompute block in node.
        // These six numbers are the whole calibration of the eigen layer: if the
        // stride, the doubling or the 0.55 were transcribed wrongly, the flame would
        // still animate and would breathe by the wrong amount, which is exactly the
        // kind of defect a side-by-side glance smears into "close enough".
        let model = shared_model();
        assert!(
            (model.jump_threshold - 71.357_143_633).abs() < 1e-6,
            "jump threshold {} is not the lab's",
            model.jump_threshold
        );
        let want = [5.758_659, 4.473_618, 5.098_121, 4.844_053, 3.444_066, 2.104_742];
        for (c, expected) in want.iter().enumerate() {
            let got = model.component_amplitude[c];
            assert!(
                (got - expected).abs() < 2e-3,
                "component {c} amplitude was {got}, the lab says {expected}"
            );
        }
    }

    #[test]
    fn the_jump_graph_matches_the_lab_row_for_row_where_it_was_sampled() {
        let model = shared_model();
        assert_eq!(model.jumps[0], vec![1]);
        assert_eq!(model.jumps[50], vec![51, 52]);
        assert_eq!(model.jumps[148], vec![105, 106, 123, 141, 142, 124, 107, 125]);
        let total: usize = model.jumps.iter().map(Vec::len).sum();
        assert_eq!(total, 623, "the jump graph is not the lab's size");
    }

    #[test]
    fn every_jump_target_is_within_the_similarity_threshold_of_the_frame_it_replaces() {
        // The property the threshold exists for, checked against the distances
        // rather than against the construction that produced them. Without it, a
        // jump is a teleport, which is what got v10 rejected.
        let model = shared_model();
        let c = &model.corpus;
        for i in 0..c.len() {
            let target = &c.frames[c.natural_next[i]];
            assert!(model.jumps[i].len() <= JUMP_CANDIDATES);
            for &j in &model.jumps[i] {
                let j = usize::from(j);
                assert_ne!(j, i, "frame {i} may not jump to itself");
                let d = frame_distance(target, &c.frames[j]);
                assert!(
                    d <= model.jump_threshold,
                    "frame {i} may jump to {j} at distance {d}, past {}",
                    model.jump_threshold
                );
            }
        }
    }

    #[test]
    fn the_jump_candidates_are_ordered_by_similarity() {
        let model = shared_model();
        let c = &model.corpus;
        for i in 0..c.len() {
            let target = &c.frames[c.natural_next[i]];
            let mut previous = -1.0_f64;
            for &j in &model.jumps[i] {
                let d = frame_distance(target, &c.frames[usize::from(j)]);
                assert!(d >= previous, "frame {i}'s candidates are out of order");
                previous = d;
            }
        }
    }

    #[test]
    fn the_components_are_unit_length_and_mutually_orthogonal() {
        // Orthogonality is what the deflation step buys. Without it the six
        // coefficients would drive one shared mode and the field would pulse rather
        // than reshape, which is a failure nobody would see as a bug.
        let model = shared_model();
        assert_eq!(model.components.len(), COMPONENT_COUNT);
        for (a, comp) in model.components.iter().enumerate() {
            assert_eq!(comp.len(), CORPUS_CELLS);
            let norm: f64 = comp.iter().map(|v| f64::from(*v) * f64::from(*v)).sum();
            assert!((norm.sqrt() - 1.0).abs() < 1e-3, "component {a} is not unit length");
            for (b, other) in model.components.iter().enumerate().skip(a + 1) {
                let dot: f64 = comp
                    .iter()
                    .zip(other.iter())
                    .map(|(x, y)| f64::from(*x) * f64::from(*y))
                    .sum();
                assert!(dot.abs() < 0.05, "components {a} and {b} overlap at {dot}");
            }
        }
    }

    #[test]
    fn the_amplitudes_fall_away_as_the_components_get_less_important() {
        // Not a strict ordering: the lab's own numbers rise from component 1 to 2.
        // What must hold is that the last component is clearly weaker than the
        // first, which is the sign the deflation is peeling modes off in order.
        let model = shared_model();
        let a = &model.component_amplitude;
        assert!(a[COMPONENT_COUNT - 1] < a[0] * 0.6, "the basis is not ordered: {a:?}");
        assert!(a.iter().all(|v| *v > 0.0), "a component has no amplitude: {a:?}");
    }

    #[test]
    fn the_torch_is_the_source_the_walk_favours() {
        use crate::flame::load_flame_corpus::SOURCE_TORCH;
        // Not a behaviour test, a guard on the constant: the filter in the engine
        // reads SOURCE_TORCH, and pointing it at the wrong source would silently
        // promote the shape the owner ranked lowest.
        assert_eq!(crate::flame::load_flame_corpus::SOURCE_NAMES[usize::from(SOURCE_TORCH)], "torch");
    }
}
