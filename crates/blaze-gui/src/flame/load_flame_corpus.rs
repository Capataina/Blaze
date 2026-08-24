//! The flame corpus: 149 frames of ASCII level grids extracted from four reference
//! animations, plus the natural-successor chain the video-texture walk follows.
//!
//! `design/flame/` is the canonical spec for all of this. The corpus ships here as
//! `assets/flame_corpus.txt`, generated from `design/flame/flame-data.js` by the
//! command written into that file's own header, so it can be rebuilt if the
//! references are ever replaced.
//!
//! **Source order is load-bearing.** A frame's natural successor is the next frame
//! *of the same source*, wrapping to that source's first frame at the end. Reordering
//! the sources, or merging them, changes which frames follow which and therefore
//! changes the animation.

/// The grid the engine runs on, matching the lab page's `C` and `R`. Callers ask for
/// whatever grid their layout wants; the field is resampled into it at the end.
pub const CORPUS_COLS: usize = 38;
pub const CORPUS_ROWS: usize = 56;
pub const CORPUS_CELLS: usize = CORPUS_COLS * CORPUS_ROWS;

/// The four reference animations, in the order the walk was built against.
pub const SOURCE_NAMES: [&str; 4] = ["torch", "pocket", "cel", "anime"];

/// The torch is the shape the owner ranked highest, and the jump filter admits it
/// unconditionally where the other three are admitted only a third of the time.
pub const SOURCE_TORCH: u8 = 0;

const CORPUS_TEXT: &str = include_str!("../../assets/flame_corpus.txt");

pub struct FlameCorpus {
    /// One entry per frame, each `CORPUS_CELLS` long, values in `[0, 1]`.
    pub frames: Vec<Vec<f32>>,
    /// Which reference animation each frame came from, as an index into
    /// [`SOURCE_NAMES`].
    pub source_of: Vec<u8>,
    /// The frame that follows each frame when the walk does not jump.
    pub natural_next: Vec<usize>,
}

impl FlameCorpus {
    pub fn len(&self) -> usize {
        self.frames.len()
    }
}

/// Parses the bundled corpus. Panics on a malformed asset, which is correct: the file
/// is compiled into the binary, so a failure here is a build-time mistake that every
/// run would hit identically rather than a condition a caller could handle.
pub fn load_bundled_corpus() -> FlameCorpus {
    let mut frames: Vec<Vec<f32>> = Vec::new();
    let mut source_of: Vec<u8> = Vec::new();
    let mut natural_next: Vec<usize> = Vec::new();

    let mut lines = CORPUS_TEXT
        .lines()
        .map(str::trim_end)
        .filter(|l| !l.is_empty() && !l.starts_with('#'));

    while let Some(header) = lines.next() {
        let parts: Vec<&str> = header.split_whitespace().collect();
        assert_eq!(parts.len(), 5, "expected a `source` header, found {header:?}");
        assert_eq!(parts[0], "source", "expected a `source` header, found {header:?}");
        let source = SOURCE_NAMES
            .iter()
            .position(|n| *n == parts[1])
            .unwrap_or_else(|| panic!("unknown corpus source {:?}", parts[1]))
            as u8;
        let src_cols: usize = parts[2].parse().expect("source cols");
        let src_rows: usize = parts[3].parse().expect("source rows");
        let frame_count: usize = parts[4].parse().expect("source frame count");

        let first_of_source = frames.len();
        for _ in 0..frame_count {
            // Read the frame at its native size, then sample it down to the engine's
            // grid with the same nearest-row rule the lab uses. Nearest rather than
            // averaging is deliberate: averaging softens the silhouette, and the
            // silhouette is what the distance transform later measures depth into.
            let rows: Vec<&str> = (0..src_rows)
                .map(|_| lines.next().expect("corpus ended inside a frame"))
                .collect();
            let mut grid = vec![0.0_f32; CORPUS_CELLS];
            for y in 0..CORPUS_ROWS {
                let sy = (y * src_rows / CORPUS_ROWS).min(src_rows - 1);
                let row = rows[sy].as_bytes();
                assert_eq!(row.len(), src_cols, "corpus row is not {src_cols} wide");
                for x in 0..CORPUS_COLS {
                    let sx = (x * src_cols / CORPUS_COLS).min(src_cols - 1);
                    let level = row[sx];
                    assert!(level.is_ascii_digit(), "corpus cell {level:?} is not a digit");
                    grid[y * CORPUS_COLS + x] = f32::from(level - b'0') / 7.0;
                }
            }
            frames.push(grid);
            source_of.push(source);
        }
        for i in first_of_source..frames.len() {
            natural_next.push(if i + 1 < frames.len() { i + 1 } else { first_of_source });
        }
    }

    assert!(!frames.is_empty(), "the corpus asset is empty");
    FlameCorpus { frames, source_of, natural_next }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_bundled_corpus_holds_the_frames_the_lab_was_tuned_against() {
        let c = load_bundled_corpus();
        assert_eq!(c.len(), 149, "the corpus is not the 149 frames the engine expects");
        assert_eq!(c.source_of.len(), 149);
        assert_eq!(c.natural_next.len(), 149);
        // Per-source counts, read off design/flame/flame-data.js.
        let count = |s: u8| c.source_of.iter().filter(|v| **v == s).count();
        assert_eq!(count(0), 26, "torch");
        assert_eq!(count(1), 13, "pocket");
        assert_eq!(count(2), 66, "cel");
        assert_eq!(count(3), 44, "anime");
    }

    #[test]
    fn every_source_wraps_to_its_own_first_frame_rather_than_into_the_next_source() {
        // The single most damaging way to get the asset order wrong: if a source ran
        // on into its neighbour, the walk would cut between animations every cycle.
        // These four indices come from the lab's own `natNext`, dumped in node.
        let c = load_bundled_corpus();
        assert_eq!(c.natural_next[0], 1);
        assert_eq!(c.natural_next[25], 0, "torch must wrap to torch");
        assert_eq!(c.natural_next[38], 26, "pocket must wrap to pocket");
        assert_eq!(c.natural_next[104], 39, "cel must wrap to cel");
        assert_eq!(c.natural_next[148], 105, "anime must wrap to anime");
        // And the boundaries sit where the frame counts say they do.
        assert_eq!(c.source_of[25], 0);
        assert_eq!(c.source_of[26], 1);
        assert_eq!(c.source_of[39], 2);
        assert_eq!(c.source_of[105], 3);
    }

    #[test]
    fn cell_values_land_on_the_eight_levels_and_match_the_lab_probes() {
        let c = load_bundled_corpus();
        for grid in &c.frames {
            assert_eq!(grid.len(), CORPUS_CELLS);
            for v in grid {
                assert!((0.0..=1.0).contains(v), "corpus value {v} is out of range");
                let level = v * 7.0;
                assert!((level - level.round()).abs() < 1e-5, "value {v} is not a level/7");
            }
        }
        // Three cells sampled out of the lab page in node, which pins the row
        // downsample as well as the /7 scaling.
        assert!((c.frames[0][1000] - 0.571_428_6).abs() < 1e-6);
        assert!((c.frames[70][1200] - 0.428_571_4).abs() < 1e-6);
        assert_eq!(c.frames[148][900], 0.0);
    }

    #[test]
    fn no_frame_is_empty_and_no_frame_is_saturated() {
        // A frame of all zeros would make the walk stall on a blank screen; a frame
        // of all sevens would defeat the distance transform.
        let c = load_bundled_corpus();
        for (i, grid) in c.frames.iter().enumerate() {
            let lit = grid.iter().filter(|v| **v > 0.0).count();
            assert!(lit > 20, "frame {i} has only {lit} lit cells");
            assert!(lit < CORPUS_CELLS, "frame {i} is entirely lit");
        }
    }
}
