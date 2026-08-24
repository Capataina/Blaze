//! The organic ASCII flame: the brand moment on the ignition screen, and the small
//! mark in the corner of the navigation rail. Both run this engine; only the grid
//! differs.
//!
//! **`design/flame/` is the canonical spec, and it is a program rather than a
//! description.** `design/flame/flame-lab.html` is the approved engine (v11, "THE
//! COMBINATION"), runnable in a browser beside its data. This module is a port of it,
//! and the workflow that produced it is part of the spec: iterate in the lab, where a
//! round costs seconds, and port afterwards. Eleven versions were needed to get here
//! and `design/flame/CLAUDE.md` records what each one failed at.
//!
//! **What it is not, and why.** Three families were built and rejected before this
//! one. A cellular fire simulation reads as exhaust. A parametric teardrop reads as a
//! logo. A spine-with-widths model, however well its parameters were measured off the
//! references, renders ribbons rather than flame, because the reference bodies are
//! wide coherent masses whose outlines change by whole lobes. The lesson recorded in
//! the spec folder is blunt: hand-modelling loses to learning from the data. So the
//! shape source here is a corpus of 149 frames extracted from four reference
//! animations, and nothing in this file invents a silhouette.
//!
//! **The three layers.**
//!
//! 1. *Sequencing, the slow envelope.* A video-texture walk over the corpus: from a
//!    frame, go to its natural successor, or sometimes jump to a frame that closely
//!    resembles that successor. Six eigenflames, their coefficients on slow noise
//!    walks, are added to every frame, so no displayed frame is ever a raw corpus
//!    frame. Transitions crossfade over about a fifth of a second.
//! 2. *Rendering, depth-gradient ASCII.* Colour comes from a distance transform,
//!    never from the source's brightness: the references have uniformly bright
//!    interiors, so luminance mapping makes them monotone. Depth into the silhouette
//!    picks both the colour and the glyph.
//! 3. *Volatility, the fast timescale.* A turbulence field multiplies the display
//!    every single frame, so the rim boils even when the pose barely moves. One
//!    timescale is an observable slideshow; two is fire. This is the layer that got
//!    v11 accepted after v10 was rejected as "still a morphing slideshow".
//!
//! **Verifying it.** No test here looks at a picture, and none needs to. Two
//! timescales is a measurement: adjacent frames differ a lot per cell while their
//! thresholded masks barely differ at all. "No block glyphs" is a character-class
//! assertion over emitted cells. "Never repeats" is frame-pair inequality over a few
//! hundred frames. Those are the tests at the bottom. Visual *quality* is a human
//! judgement and remains one.

use crate::flame::build_flame_eigenbasis::{COMPONENT_COUNT, FlameCorpusModel, shared_model};
use crate::theme::design_tokens::{FLAME_GLYPHS, flame_depth_colour};
use crate::flame::load_flame_corpus::{CORPUS_CELLS, CORPUS_COLS, CORPUS_ROWS, SOURCE_TORCH};
use crate::flame::sample_flame_noise::{hash_unit, value_noise};
use egui::{Align2, Color32, FontId, Painter, Pos2, Rect};

/// The field advances at a fixed rate regardless of the display's frame rate, so the
/// flame looks the same on a 60Hz laptop and a 120Hz monitor. Thirty is the lab's
/// rate and is a floor rather than a preference: below it the fast turbulence layer
/// stops reading as boil and starts reading as flicker.
const FIELD_UPDATES_PER_SECOND: f64 = 30.0;
const SECONDS_PER_UPDATE: f32 = 1.0 / 30.0;

/// Frames a crossfade takes, so a transition lasts about 0.2s at 30fps.
const CROSSFADE_FRAMES: f64 = 6.0;

/// How often the walk jumps instead of stepping to the natural successor.
const JUMP_PROBABILITY: f32 = 0.32;

/// How often a non-torch frame survives the jump filter. Torch frames always do: the
/// owner ranked the torch shape highest and the anime shape lowest, and this is where
/// that ranking is expressed.
const NON_TORCH_ADMISSION: f32 = 0.33;

/// How strongly the eigenflames reshape each frame. The lab's hero panel; its
/// neighbours at 0.2 and 1.1 were shown as "subtle breathing" and "half invention",
/// and this is the one that was picked.
const EIGEN_AMPLITUDE: f32 = 0.45;

/// How far the displayed field moves toward its target each update. Below 1.0 this is
/// the temporal smoothing that turns a sequence of frames into a flow; at 1.0 the
/// crossfades read as slides, which is the v10 rejection.
const FIELD_CHASE: f32 = 0.45;

/// A cell is lit above this. It gates the *boiled* field, not the smoothed one, so
/// the turbulence layer decides the silhouette's edge and the rim shimmers.
const LIT_THRESHOLD: f32 = 0.07;

/// Horizontal dilation weight: a lit cell lends this much of itself to each
/// neighbour, fattening the body by about a glyph on each side. Without it a
/// 38-column body renders as filigree once the distance transform has eaten the rim.
const DILATION: f32 = 0.88;

/// Diagonal step cost in the chamfer distance transform. 1.4 approximates root two.
const DIAGONAL_COST: f32 = 1.4;

/// Larger than any distance reachable on a grid this size, standing in for infinity.
const UNREACHED: f32 = 999.0;

/// How fast the depth normaliser follows the deepest cell. Smoothed, because taking
/// the maximum raw makes the whole gradient pulse whenever one cell changes depth.
const MAX_DEPTH_CHASE: f32 = 0.15;

/// Updates run in the constructor so the first painted frame is a settled flame.
/// Without this the field starts at zero and chases its target at 45% per update, so
/// frame one is a dim rim-only smudge. That is invisible in the window, where the
/// flame settles within a third of a second, and permanent under reduced motion,
/// where the field is never advanced at all.
const WARM_UP_UPDATES: usize = 30;

/// Real seconds of backlog beyond which catch-up is abandoned rather than burst-run.
/// A stalled window otherwise returns to a flame that has fast-forwarded through
/// however long the stall lasted.
const MAX_CATCH_UP_SECONDS: f32 = 0.25;

/// One painted character cell.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FlameCell {
    pub glyph: char,
    pub colour: Color32,
}

pub struct OrganicAsciiFlame {
    cols: usize,
    rows: usize,
    seed: f64,

    /// Seconds of engine time. Drives both noise layers, so it is f64: an f32 second
    /// counter loses resolution after a few hours and the app has no step cap.
    time: f64,
    /// Real seconds banked toward the next update.
    accumulator: f32,

    /// The frame being crossfaded out of, the one being crossfaded into, and how far
    /// between them the walk currently sits.
    current: usize,
    next: usize,
    /// f64 rather than f32 because it accumulates a sixth every update forever. In
    /// f32 the running total drifts far enough to move a crossfade boundary by a
    /// whole frame after a few seconds, and from there the walk is on a different
    /// path from the lab's for good. Caught by the glyph-for-glyph test, which
    /// matched exactly at frame 30 and differed in 455 cells at frame 120.
    blend: f64,
    coefficients: [f32; COMPONENT_COUNT],

    /// Scratch, all reused between updates rather than reallocated.
    corpus_target: Vec<f32>,
    display_target: Vec<f32>,
    field: Vec<f32>,
    boiled: Vec<f32>,
    depth: Vec<f32>,
    max_depth: f32,

    cells: Vec<Option<FlameCell>>,

    #[cfg(test)]
    updates: usize,
    /// How many times the walk took the jump branch with a candidate available.
    /// Counted at the branch rather than at the outcome: a jump often lands on the
    /// natural successor anyway, so counting effective jumps undercounts the layer's
    /// activity fivefold and would read as the filter being broken.
    #[cfg(test)]
    jump_branch_taken: usize,
}

impl OrganicAsciiFlame {
    pub fn new(cols: usize, rows: usize, seed: u32) -> Self {
        let model = shared_model();
        let cells = cols * rows;
        let mut flame = Self {
            cols,
            rows,
            seed: f64::from(seed),
            time: 0.0,
            accumulator: 0.0,
            current: 0,
            next: model.corpus.natural_next[0],
            blend: 0.0,
            coefficients: [0.0; COMPONENT_COUNT],
            corpus_target: vec![0.0; CORPUS_CELLS],
            display_target: vec![0.0; cells],
            field: vec![0.0; cells],
            boiled: vec![0.0; cells],
            depth: vec![0.0; cells],
            max_depth: 1.0,
            cells: vec![None; cells],
            #[cfg(test)]
            updates: 0,
            #[cfg(test)]
            jump_branch_taken: 0,
        };
        for _ in 0..WARM_UP_UPDATES {
            flame.update(model);
        }
        flame
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn cell(&self, x: usize, y: usize) -> Option<FlameCell> {
        if x >= self.cols || y >= self.rows {
            return None;
        }
        self.cells[y * self.cols + x]
    }

    /// Advances the field by real elapsed time, in fixed steps.
    ///
    /// Not calling this leaves the flame on a complete, settled frame, which is what
    /// reduced motion wants: the shape is there, and nothing about it moves.
    pub fn advance(&mut self, dt_seconds: f32) {
        let model = shared_model();
        self.accumulator += dt_seconds.max(0.0);
        if self.accumulator > MAX_CATCH_UP_SECONDS {
            self.accumulator = SECONDS_PER_UPDATE;
        }
        while self.accumulator >= SECONDS_PER_UPDATE {
            self.accumulator -= SECONDS_PER_UPDATE;
            self.update(model);
        }
    }

    /// One field update: walk, resample, smooth, boil, measure depth, pick glyphs.
    fn update(&mut self, model: &FlameCorpusModel) {
        #[cfg(test)]
        {
            self.updates += 1;
        }
        self.time += 1.0 / FIELD_UPDATES_PER_SECOND;
        self.step_walk(model);
        self.compose_corpus_target(model);
        self.resample_into_display_grid();
        for k in 0..self.field.len() {
            self.field[k] += (self.display_target[k] - self.field[k]) * FIELD_CHASE;
        }
        self.dilate_and_boil();
        self.measure_depth();
        self.choose_cells();
    }

    /// Advances the crossfade, and picks a new destination whenever one completes.
    fn step_walk(&mut self, model: &FlameCorpusModel) {
        self.blend += 1.0 / CROSSFADE_FRAMES;
        while self.blend >= 1.0 {
            self.blend -= 1.0;
            self.current = self.next;
            let mut destination = model.corpus.natural_next[self.current];
            if hash_unit((self.time * 17.0).trunc(), 2.0, self.seed) < JUMP_PROBABILITY {
                // The filter admits every torch frame and a third of everything else,
                // so the walk drifts toward the shape the owner ranked highest
                // without ever being confined to it.
                let admitted: Vec<u16> = model.jumps[self.current]
                    .iter()
                    .copied()
                    .filter(|j| {
                        model.corpus.source_of[usize::from(*j)] == SOURCE_TORCH
                            || hash_unit(
                                f64::from(*j),
                                (self.time * 7.0).trunc(),
                                self.seed,
                            ) < NON_TORCH_ADMISSION
                    })
                    .collect();
                if !admitted.is_empty() {
                    #[cfg(test)]
                    {
                        self.jump_branch_taken += 1;
                    }
                    let pick = hash_unit((self.time * 23.0).trunc(), 3.0, self.seed);
                    let index = (pick * admitted.len() as f32) as usize;
                    destination = usize::from(admitted[index.min(admitted.len() - 1)]);
                }
            }
            self.next = destination;
        }
    }

    /// The crossfaded pair, plus the eigenflame field, at corpus resolution.
    fn compose_corpus_target(&mut self, model: &FlameCorpusModel) {
        for i in 0..COMPONENT_COUNT {
            // Each coefficient walks its own slow noise line at its own rate, so the
            // six modes never come back into phase and the body never repeats a pose.
            let walk = f64::from(value_noise(
                self.time * 0.35 * (0.6 + i as f64 * 0.13),
                i as f64 * 7.7,
                self.seed + i as f64,
            ));
            // Computed in f64 and rounded once at the store, as the lab does. Doing
            // the chain in f32 rounds four times and the coefficients drift.
            self.coefficients[i] = ((walk - 0.5)
                * 2.0
                * f64::from(model.component_amplitude[i])
                * f64::from(EIGEN_AMPLITUDE)
                / 7.0) as f32;
        }
        let w = self.blend * self.blend * (3.0 - 2.0 * self.blend);
        let a = &model.corpus.frames[self.current];
        let b = &model.corpus.frames[self.next];
        for k in 0..CORPUS_CELLS {
            let mut v = f64::from(a[k]) * (1.0 - w) + f64::from(b[k]) * w;
            for i in 0..COMPONENT_COUNT {
                v += f64::from(self.coefficients[i]) * f64::from(model.components[i][k]);
            }
            self.corpus_target[k] = v as f32;
        }
    }

    /// Bilinear resample from the engine's 38 by 56 grid into whatever grid the
    /// caller asked for. Identity when they match.
    ///
    /// The corpus is portrait at 38:56 and the ignition screen's grid is square, so
    /// the flame is stretched about 9% wider there than in the lab. That is accepted
    /// rather than corrected: fixing it means changing the caller's grid, which moves
    /// the wordmark under it, and 9% on a flame is not a shape anybody can hold in
    /// mind well enough to miss.
    fn resample_into_display_grid(&mut self) {
        if self.cols == CORPUS_COLS && self.rows == CORPUS_ROWS {
            self.display_target.copy_from_slice(&self.corpus_target);
            return;
        }
        for y in 0..self.rows {
            let sy = ((y as f32 + 0.5) / self.rows as f32 * CORPUS_ROWS as f32 - 0.5)
                .clamp(0.0, (CORPUS_ROWS - 1) as f32);
            let (y0, fy) = (sy.floor(), sy - sy.floor());
            let y0 = y0 as usize;
            let y1 = (y0 + 1).min(CORPUS_ROWS - 1);
            for x in 0..self.cols {
                let sx = ((x as f32 + 0.5) / self.cols as f32 * CORPUS_COLS as f32 - 0.5)
                    .clamp(0.0, (CORPUS_COLS - 1) as f32);
                let (x0, fx) = (sx.floor(), sx - sx.floor());
                let x0 = x0 as usize;
                let x1 = (x0 + 1).min(CORPUS_COLS - 1);
                let top = self.corpus_target[y0 * CORPUS_COLS + x0] * (1.0 - fx)
                    + self.corpus_target[y0 * CORPUS_COLS + x1] * fx;
                let bottom = self.corpus_target[y1 * CORPUS_COLS + x0] * (1.0 - fx)
                    + self.corpus_target[y1 * CORPUS_COLS + x1] * fx;
                self.display_target[y * self.cols + x] = top + (bottom - top) * fy;
            }
        }
    }

    /// The fast timescale. Widens the body by a glyph each side, then multiplies the
    /// whole field by a turbulence layer that moves far faster than the pose does.
    fn dilate_and_boil(&mut self) {
        for y in 0..self.rows {
            for x in 0..self.cols {
                let k = y * self.cols + x;
                let mut v = self.field[k];
                if x > 0 {
                    v = v.max(self.field[k - 1] * DILATION);
                }
                if x + 1 < self.cols {
                    v = v.max(self.field[k + 1] * DILATION);
                }
                // Two noise fields at different rates: a fast one rising through the
                // body, and a slower wide one that modulates how violent it is.
                let fast = value_noise(
                    x as f64 * 0.85,
                    y as f64 * 0.6 - self.time * 7.5,
                    self.seed + 201.0,
                );
                let slow = value_noise(
                    x as f64 * 0.3 + self.time * 3.7,
                    y as f64 * 0.25,
                    self.seed + 207.0,
                );
                self.boiled[k] = v * (0.72 + 0.56 * fast * (0.55 + 0.45 * slow));
            }
        }
    }

    /// Two-pass chamfer distance transform: every lit cell learns how deep inside the
    /// silhouette it sits. This is the whole colour model. Mapping the corpus's own
    /// brightness instead produces a monotone blob, because the references have
    /// uniformly bright interiors.
    fn measure_depth(&mut self) {
        let (cols, rows) = (self.cols, self.rows);
        for k in 0..self.depth.len() {
            self.depth[k] = if self.boiled[k] > LIT_THRESHOLD { UNREACHED } else { 0.0 };
        }
        for y in 0..rows {
            for x in 0..cols {
                let k = y * cols + x;
                if self.depth[k] == 0.0 {
                    continue;
                }
                let mut d = self.depth[k];
                if x > 0 {
                    d = d.min(self.depth[k - 1] + 1.0);
                }
                if y > 0 {
                    d = d.min(self.depth[k - cols] + 1.0);
                    if x > 0 {
                        d = d.min(self.depth[k - cols - 1] + DIAGONAL_COST);
                    }
                    if x + 1 < cols {
                        d = d.min(self.depth[k - cols + 1] + DIAGONAL_COST);
                    }
                }
                self.depth[k] = d;
            }
        }
        for y in (0..rows).rev() {
            for x in (0..cols).rev() {
                let k = y * cols + x;
                if self.depth[k] == 0.0 {
                    continue;
                }
                let mut d = self.depth[k];
                if x + 1 < cols {
                    d = d.min(self.depth[k + 1] + 1.0);
                }
                if y + 1 < rows {
                    d = d.min(self.depth[k + cols] + 1.0);
                    if x + 1 < cols {
                        d = d.min(self.depth[k + cols + 1] + DIAGONAL_COST);
                    }
                    if x > 0 {
                        d = d.min(self.depth[k + cols - 1] + DIAGONAL_COST);
                    }
                }
                self.depth[k] = d;
            }
        }
        let deepest = self
            .depth
            .iter()
            .filter(|d| **d < UNREACHED)
            .fold(1.0_f32, |acc, d| acc.max(*d));
        self.max_depth += (deepest - self.max_depth) * MAX_DEPTH_CHASE;
    }

    /// Depth to a glyph and a colour, per cell.
    fn choose_cells(&mut self) {
        let ramp = FLAME_GLYPHS.len();
        for y in 0..self.rows {
            for x in 0..self.cols {
                let k = y * self.cols + x;
                if self.boiled[k] <= LIT_THRESHOLD {
                    self.cells[k] = None;
                    continue;
                }
                let depth = (self.depth[k] / self.max_depth).min(1.0);
                // A cell that has only just crossed the threshold reads as shallow
                // whatever its depth, so newly appearing cells fade in through the
                // rim colours instead of popping at full brightness.
                let strength = ((self.boiled[k] - LIT_THRESHOLD) * 3.4).min(1.0);
                let d = depth * strength;
                // The dither is hashed on the cell rather than on time, so the glyph
                // texture is stable and the eye reads motion in the shape rather than
                // in the characters.
                let dither = hash_unit(x as f64, y as f64, 5.0) * 0.9;
                let index = ((d * (ramp as f32 - 0.01) + dither) as usize).min(ramp - 1);
                self.cells[k] =
                    Some(FlameCell { glyph: FLAME_GLYPHS[index], colour: flame_depth_colour(d) });
            }
        }
    }

    /// Paints the field into `rect`.
    ///
    /// The font is oversized against the row height because a character cell is about
    /// 0.6 as wide as it is tall while the design grid's cells are square. At 1.4 the
    /// glyph advance covers about 80% of the cell pitch horizontally, which is the
    /// ratio the lab page draws at; at the row height it would leave vertical gutters
    /// and the body would read as scan lines.
    pub fn paint(&self, painter: &Painter, rect: Rect) {
        let cell_w = rect.width() / self.cols as f32;
        let cell_h = rect.height() / self.rows as f32;
        let font = FontId::monospace(cell_h * 1.4);
        for y in 0..self.rows {
            for x in 0..self.cols {
                let Some(cell) = self.cells[y * self.cols + x] else {
                    continue;
                };
                let pos = Pos2::new(
                    rect.left() + x as f32 * cell_w + cell_w * 0.5,
                    rect.top() + y as f32 * cell_h + cell_h * 0.5,
                );
                painter.text(pos, Align2::CENTER_CENTER, cell.glyph, font.clone(), cell.colour);
            }
        }
    }

    /// The size a flame of this grid wants, at a given cell height.
    pub fn preferred_size(&self, cell_height: f32) -> egui::Vec2 {
        egui::vec2(self.cols as f32 * cell_height * 0.62, self.rows as f32 * cell_height)
    }

    /// The field as plain text, one line per row. The `--flame-preview` command's
    /// output, and the instrument most of the tests below read.
    pub fn render_to_text(&self) -> String {
        let mut out = String::with_capacity((self.cols + 1) * self.rows);
        for y in 0..self.rows {
            for x in 0..self.cols {
                out.push(self.cell(x, y).map(|c| c.glyph).unwrap_or(' '));
            }
            out.push('\n');
        }
        out
    }

    /// The smoothed pose field, before the fast turbulence layer multiplies into it.
    /// This is the slow timescale on its own, which is what the two-timescale test
    /// has to be able to see separately from what is displayed.
    #[cfg(test)]
    fn pose_field(&self) -> &[f32] {
        &self.field
    }

    #[cfg(test)]
    fn displayed_field(&self) -> &[f32] {
        &self.boiled
    }
}

/// Renders a flame as plain text, for the `--flame-preview` command.
pub fn preview_as_text(cols: usize, rows: usize, seed: u32, seconds: f32) -> String {
    let mut flame = OrganicAsciiFlame::new(cols, rows, seed);
    let mut t = 0.0;
    while t < seconds {
        flame.advance(SECONDS_PER_UPDATE);
        t += SECONDS_PER_UPDATE;
    }
    flame.render_to_text()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The two grids the app actually asks for: the ignition screen and the rail
    /// mini-mark. Every property below is checked on both, because the mini-mark is
    /// the same engine at a scale where the resampler is doing real work.
    const SHIPPED_GRIDS: [(usize, usize); 2] = [(46, 46), (17, 19)];

    /// One call, one field update. Driving `advance` at exactly the update period is
    /// what makes "adjacent frames" mean something.
    fn tick(flame: &mut OrganicAsciiFlame) {
        flame.advance(SECONDS_PER_UPDATE);
    }

    fn lit_mask(field: &[f32]) -> Vec<bool> {
        field.iter().map(|v| *v > LIT_THRESHOLD).collect()
    }

    fn intersection_over_union(a: &[bool], b: &[bool]) -> f32 {
        let mut intersection = 0usize;
        let mut union = 0usize;
        for (x, y) in a.iter().zip(b.iter()) {
            if *x && *y {
                intersection += 1;
            }
            if *x || *y {
                union += 1;
            }
        }
        if union == 0 { 1.0 } else { intersection as f32 / union as f32 }
    }

    /// Frames the lab page itself produced, driven headless in node. See the asset's
    /// own header for how to regenerate them.
    const LAB_REFERENCE_FRAMES: &str = include_str!("../../assets/flame_lab_reference_frames.txt");

    #[test]
    fn the_port_reproduces_the_lab_page_glyph_for_glyph() {
        // The check that makes every other test here worth something, and the one a
        // side-by-side glance cannot make: the approved engine is a program, so
        // fidelity to it is an equality rather than a judgement. Both frames match at
        // 2128 of 2128 cells, which is every cell in the grid.
        //
        // This is what caught the one real transcription defect in the port. The
        // frame distance that ranks jump candidates was subtracting in f32 and
        // widening afterwards; the lab subtracts in f64. The difference is about one
        // part in ten million, and it was enough to swap two equally distant
        // candidates in one frame's jump list. Nothing about the flame looked wrong,
        // and the walk would have diverged from the approved one forever.
        let mut lines = LAB_REFERENCE_FRAMES.lines().filter(|l| !l.starts_with('#')).peekable();
        let mut frames_checked = 0usize;
        while let Some(header) = lines.next() {
            let mut parts = header.split_whitespace();
            assert_eq!(parts.next(), Some("frame"), "expected a frame header, found {header:?}");
            let seed: u32 = parts.next().expect("seed").parse().expect("seed is a number");
            let until: usize = parts.next().expect("frame").parse().expect("frame is a number");
            let theirs: Vec<&str> = (0..CORPUS_ROWS)
                .map(|_| lines.next().expect("the reference frame is short"))
                .collect();

            let mut flame = OrganicAsciiFlame::new(CORPUS_COLS, CORPUS_ROWS, seed);
            assert!(until >= WARM_UP_UPDATES, "the reference frame precedes the warm-up");
            for _ in 0..until - WARM_UP_UPDATES {
                tick(&mut flame);
            }
            let text = flame.render_to_text();
            let ours: Vec<&str> = text.lines().collect();

            let mut differing = 0usize;
            for y in 0..CORPUS_ROWS {
                let mine: Vec<char> = ours[y].chars().collect();
                let lab: Vec<char> = theirs[y]
                    .chars()
                    .chain(std::iter::repeat(' '))
                    .take(CORPUS_COLS)
                    .collect();
                for x in 0..CORPUS_COLS {
                    if mine[x] != lab[x] {
                        if differing == 0 {
                            eprintln!(
                                "seed {seed} frame {until}: first difference at {x},{y}: ours {:?}, the lab's {:?}",
                                mine[x], lab[x]
                            );
                        }
                        differing += 1;
                    }
                }
            }
            assert_eq!(
                differing,
                0,
                "seed {seed} frame {until}: {differing} of {} cells differ from the lab",
                CORPUS_COLS * CORPUS_ROWS
            );
            frames_checked += 1;
        }
        assert!(frames_checked >= 2, "only {frames_checked} reference frames were checked");
    }

    #[test]
    fn no_block_glyph_is_ever_emitted() {
        // The spec's first trap. An earlier engine ramped into `█`, which stacked into
        // solid bars and read as a chart rather than a flame, and the glyph was
        // banned outright. This checks the ramp's character class and then every cell
        // the engine actually paints, because a ramp can be clean and a colour or a
        // fallback path can still push a block through.
        const BANNED: [char; 6] = ['█', '▓', '▒', '░', '▄', '▀'];
        for g in FLAME_GLYPHS {
            assert!(!BANNED.contains(&g), "the ramp still carries the block glyph {g:?}");
            assert!(
                g.is_ascii_graphic() || g == '·',
                "ramp glyph {g:?} is neither ASCII nor the one verified middle dot"
            );
        }
        for (cols, rows) in SHIPPED_GRIDS {
            let mut flame = OrganicAsciiFlame::new(cols, rows, 0xB1A2E);
            for _ in 0..400 {
                tick(&mut flame);
                for y in 0..rows {
                    for x in 0..cols {
                        if let Some(cell) = flame.cell(x, y) {
                            assert!(
                                !BANNED.contains(&cell.glyph),
                                "a block glyph {:?} was painted at {x},{y}",
                                cell.glyph
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn the_engine_runs_on_two_timescales_at_once() {
        // The property that separates fire from an observable slideshow, and the one
        // v10 was rejected for lacking. Two things have to be true at once: the
        // displayed field must churn faster than the pose underneath it, and the pose
        // must still be recognisably the same body from frame to frame.
        //
        // The churn ratio is the load-bearing half. It is displayed churn over pose
        // churn, and it is exactly 1.0 if the turbulence layer is removed, because
        // then the displayed field *is* the pose. So a ratio above 1 is not a vague
        // "it moves" assertion; it is the fast timescale existing.
        //
        // Measured over 300 frames, alongside the same statistic computed from
        // design/flame/flame-lab.html driven in node, which is what says this is a
        // faithful port rather than merely a working one:
        //
        //     grid     display churn   pose churn   ratio   pose mask IoU
        //     46x46           0.0660       0.0461    1.43          0.9608
        //     17x19           0.0626       0.0460    1.36          0.9616
        //     38x56           0.0676       0.0474    1.42          0.9608
        //     the lab         0.0655       0.0457    1.43          0.9618
        //
        // The thresholds sit well below the measurements. They are deliberately not
        // tight: this is a guard against a layer going missing, not a pin on the
        // exact texture, and the numbers above are the pin.
        for (cols, rows) in SHIPPED_GRIDS {
            let mut flame = OrganicAsciiFlame::new(cols, rows, 0xB1A2E);
            let mut previous_display = flame.displayed_field().to_vec();
            let mut previous_pose = flame.pose_field().to_vec();
            let mut previous_mask = lit_mask(&previous_pose);
            let (mut display_churn, mut display_level) = (0.0_f64, 0.0_f64);
            let (mut pose_churn, mut pose_level) = (0.0_f64, 0.0_f64);
            let mut mask_iou = 0.0_f64;
            const FRAMES: usize = 300;
            let mean = |v: &[f32]| v.iter().map(|x| f64::from(*x)).sum::<f64>() / v.len() as f64;
            let change = |a: &[f32], b: &[f32]| {
                a.iter().zip(b.iter()).map(|(x, y)| f64::from((x - y).abs())).sum::<f64>()
                    / a.len() as f64
            };
            for _ in 0..FRAMES {
                tick(&mut flame);
                let display = flame.displayed_field();
                display_churn += change(display, &previous_display);
                display_level += mean(display);
                let pose = flame.pose_field();
                pose_churn += change(pose, &previous_pose);
                pose_level += mean(pose);
                let mask = lit_mask(pose);
                mask_iou += f64::from(intersection_over_union(&mask, &previous_mask));
                previous_display = display.to_vec();
                previous_pose = pose.to_vec();
                previous_mask = mask;
            }
            let ratio = (display_churn / display_level) / (pose_churn / pose_level);
            let iou = mask_iou / FRAMES as f64;
            assert!(
                ratio > 1.20,
                "{cols}x{rows}: the fast timescale is missing or weak, churn ratio {ratio:.3}"
            );
            assert!(
                iou > 0.90,
                "{cols}x{rows}: the pose is not the slow timescale, mask IoU {iou:.4}"
            );
        }
    }

    #[test]
    fn the_deepest_cell_is_painted_in_the_top_band_of_the_gradient() {
        // Colour comes from depth into the silhouette, so the cell furthest inside
        // the body must be the one nearest the near-white core. If depth and colour
        // were ever wired the other way round the flame would still animate happily
        // and would look inside out.
        for (cols, rows) in SHIPPED_GRIDS {
            let mut flame = OrganicAsciiFlame::new(cols, rows, 0xB1A2E);
            for _ in 0..90 {
                tick(&mut flame);
            }
            let mut deepest = (0usize, -1.0_f32);
            for k in 0..cols * rows {
                if flame.cells[k].is_some() && flame.depth[k] < UNREACHED && flame.depth[k] > deepest.1
                {
                    deepest = (k, flame.depth[k]);
                }
            }
            assert!(deepest.1 > 1.0, "{cols}x{rows}: the body has no interior at all");
            let colour = flame.cells[deepest.0].expect("the deepest cell is lit").colour;
            // The top band is the bright zone the 20/20/20/40 positioning creates:
            // everything past the fourth stop at 0.6. Not the last stop itself, and
            // that distinction is the engine's rather than a concession. The colour
            // is driven by depth *times* the cell's own strength, so the deepest cell
            // is only at the very top of the range when it is also fully lit, and it
            // usually sits a little below. Measured at 46x46 after 90 frames it lands
            // around 0.81 of the range, which is inside the bright zone and short of
            // the extreme.
            let band_floor = flame_depth_colour(0.6);
            let rim = flame_depth_colour(0.0);
            assert!(
                colour.r() >= band_floor.r()
                    && colour.g() >= band_floor.g()
                    && colour.b() >= band_floor.b(),
                "{cols}x{rows}: the deepest cell is {colour:?}, cooler than the bright zone's floor {band_floor:?}"
            );
            assert!(colour != rim, "{cols}x{rows}: the deepest cell is painted in the rim colour");
            // And the rim really is at the other end, so this is a gradient across
            // the body rather than one hot cell in a flat field.
            let shallowest = (0..cols * rows)
                .filter(|k| flame.cells[*k].is_some())
                .min_by(|a, b| flame.depth[*a].partial_cmp(&flame.depth[*b]).expect("finite"))
                .expect("the body has lit cells");
            let shallow_colour = flame.cells[shallowest].expect("lit").colour;
            assert!(
                shallow_colour.g() < colour.g(),
                "{cols}x{rows}: the shallowest cell {shallow_colour:?} is not cooler than the deepest {colour:?}"
            );
        }
    }

    #[test]
    fn the_sequence_never_repeats_a_frame() {
        // Everything is hash and value noise driven, with no cycle length anywhere,
        // so this must hold for as long as anyone watches. Four hundred frames is
        // thirteen seconds of ignition, and the corpus is only 149 frames, so a
        // walk that quietly fell back to replaying the corpus would collide here.
        let mut flame = OrganicAsciiFlame::new(46, 46, 0xB1A2E);
        let mut seen: Vec<String> = Vec::new();
        for _ in 0..400 {
            tick(&mut flame);
            seen.push(flame.render_to_text());
        }
        for (i, a) in seen.iter().enumerate() {
            for (j, b) in seen.iter().enumerate().skip(i + 1) {
                assert_ne!(a, b, "frames {i} and {j} are identical");
            }
        }
    }

    #[test]
    fn the_walk_never_leaves_the_corpus_and_never_stalls() {
        // A jump index off the end of the corpus would panic; a jump filter that
        // admitted nothing would leave the pair of indices pinned. Both are silent
        // until they are not, so this drives the walk hard and watches them.
        let model = shared_model();
        let mut flame = OrganicAsciiFlame::new(38, 56, 0xB1A2E);
        let mut visited = std::collections::HashSet::new();
        let mut transitions = 0usize;
        let mut previous = flame.current;
        for _ in 0..6000 {
            tick(&mut flame);
            assert!(flame.current < model.corpus.len());
            assert!(flame.next < model.corpus.len());
            visited.insert(flame.current);
            if flame.current != previous {
                transitions += 1;
                previous = flame.current;
            }
        }
        assert_eq!(transitions, 1000, "the walk did not step once per crossfade");
        assert_eq!(
            visited.len(),
            26,
            "the walk reached {} corpus frames, not the torch's 26",
            visited.len()
        );
    }

    #[test]
    fn the_walk_stays_inside_the_torch_source_and_the_jump_machinery_is_live() {
        // This is a finding, pinned as a test so nobody "fixes" it later.
        //
        // design/flame/CLAUDE.md describes the walk as torch-weighted about 3:1 with
        // anime admitted at 0.33, which reads as a mix. It is not one. The jump
        // candidates for a frame are the frames most similar to its natural
        // successor, similar frames come from the same animation, and the 1.35
        // similarity threshold is tight enough that no torch frame has a non-torch
        // candidate at all. So the walk starts on the torch and never leaves it, on
        // every seed.
        //
        // Confirmed against design/flame/flame-lab.html driven in node over 6000
        // frames on four seeds: source hits [6000, 0, 0, 0] every time, with 305 to
        // 326 jumps actually taken. So the jump layer is doing real work inside the
        // torch, and the source filter is inert rather than broken.
        //
        // The other three animations are not wasted. The eigenflame basis is built
        // over all 149 frames, so pocket, cel and anime shape every displayed frame
        // through the components; they simply never appear as a pose.
        let model = shared_model();
        let mut flame = OrganicAsciiFlame::new(38, 56, 0xB1A2E);
        let mut hits = [0usize; 4];
        let baseline = flame.jump_branch_taken;
        for _ in 0..6000 {
            tick(&mut flame);
            hits[usize::from(model.corpus.source_of[flame.current])] += 1;
        }
        let jumps = flame.jump_branch_taken - baseline;
        assert_eq!(hits, [6000, 0, 0, 0], "the walk left the torch: {hits:?}");
        assert!(
            (250..400).contains(&jumps),
            "the jump layer is not live: {jumps} jumps in 6000 frames, the lab takes 305 to 326"
        );
    }

    #[test]
    fn the_same_seed_gives_the_same_flame_and_a_different_seed_does_not() {
        // Reproducibility is what makes every other test here meaningful, and it is
        // not free: the engine reads a process-wide shared model, so a build order
        // dependency in that model would show up as this test flapping.
        let a = preview_as_text(30, 34, 7, 1.5);
        let b = preview_as_text(30, 34, 7, 1.5);
        assert_eq!(a, b, "the same seed produced two different flames");
        let c = preview_as_text(30, 34, 8, 1.5);
        assert_ne!(a, c, "two seeds produced the same flame");
    }

    #[test]
    fn the_constructor_leaves_a_settled_flame_for_reduced_motion_to_hold() {
        // Reduced motion never calls `advance`, so whatever the constructor leaves is
        // what that viewer sees forever. Before the warm-up loop existed, that was a
        // field still chasing its first target: a dim, rim-only smudge at about a
        // fifth of the coverage. The comparison is against a flame that has been
        // advanced for a second, which is the same thing the constructor now does.
        for (cols, rows) in SHIPPED_GRIDS {
            let cold = OrganicAsciiFlame::new(cols, rows, 0xB1A2E);
            let lit = (0..cols * rows).filter(|k| cold.cells[*k].is_some()).count();
            let mut warm = OrganicAsciiFlame::new(cols, rows, 0xB1A2E);
            for _ in 0..30 {
                tick(&mut warm);
            }
            let settled = (0..cols * rows).filter(|k| warm.cells[*k].is_some()).count();
            assert!(
                lit as f32 > settled as f32 * 0.6,
                "{cols}x{rows}: the first frame lights {lit} cells against {settled} settled"
            );
        }
    }

    #[test]
    fn a_long_stall_does_not_burst_run_the_engine() {
        // The window can be suspended for a minute. Catching up frame by frame would
        // fast-forward the flame through the whole stall the moment it came back.
        let mut stalled = OrganicAsciiFlame::new(24, 28, 3);
        stalled.advance(60.0);
        assert_eq!(stalled.updates, WARM_UP_UPDATES + 1, "the stall ran more than one update");
        let mut stepped = OrganicAsciiFlame::new(24, 28, 3);
        tick(&mut stepped);
        assert_eq!(
            stalled.render_to_text(),
            stepped.render_to_text(),
            "a 60 second stall ran more than one update"
        );
    }

    #[test]
    fn zero_and_tiny_time_steps_bank_rather_than_advancing_or_stalling() {
        // A 240Hz display hands the flame eight sub-steps per update, and dropping
        // seven of them would quietly run the engine at a fifth of its design rate.
        let mut flame = OrganicAsciiFlame::new(24, 28, 3);
        let before = flame.render_to_text();
        let banked = flame.updates;
        for _ in 0..10 {
            flame.advance(0.0);
        }
        assert_eq!(flame.updates, banked, "a zero step advanced the field");
        assert_eq!(flame.render_to_text(), before, "a zero step changed the picture");

        // Sixty sub-steps is exactly a quarter second, which is seven and a half
        // updates. Seven run and the remainder stays banked. The expectation is exact
        // rather than approximate because f32 accumulation is deterministic.
        for _ in 0..60 {
            flame.advance(1.0 / 240.0);
        }
        assert_eq!(flame.updates - banked, 7, "sub-steps did not accumulate correctly");
        let mut reference = OrganicAsciiFlame::new(24, 28, 3);
        for _ in 0..7 {
            tick(&mut reference);
        }
        assert_eq!(
            flame.render_to_text(),
            reference.render_to_text(),
            "sub-steps produced a different field from whole steps"
        );
    }

    #[test]
    fn the_body_is_wider_low_than_high_on_every_grid_the_app_uses() {
        // The cheapest possible check that this is a flame rather than a column, and
        // the one property that survived from the engine this replaced. It also
        // catches a resampler flipped vertically, which nothing else here would.
        for (cols, rows) in SHIPPED_GRIDS {
            let mut flame = OrganicAsciiFlame::new(cols, rows, 0xB1A2E);
            for _ in 0..120 {
                tick(&mut flame);
            }
            let text = flame.render_to_text();
            let lines: Vec<&str> = text.lines().collect();
            let width = |r: &str| r.chars().filter(|c| *c != ' ').count();
            let tip: usize = lines[..rows / 4].iter().map(|r| width(r)).sum();
            let belly: usize =
                lines[rows / 2..3 * rows / 4].iter().map(|r| width(r)).sum();
            assert!(belly > tip, "{cols}x{rows}: belly {belly} is not wider than tip {tip}");
        }
    }

    #[test]
    fn every_cell_the_engine_paints_is_finite_and_inside_the_grid() {
        // The flame this replaced painted a solid row for months because a NaN made
        // every comparison false. Nothing here raises a fractional power, but the
        // guard is cheap and the failure was expensive.
        for (cols, rows) in SHIPPED_GRIDS {
            let mut flame = OrganicAsciiFlame::new(cols, rows, 0xB1A2E);
            for _ in 0..200 {
                tick(&mut flame);
                for v in flame.displayed_field() {
                    assert!(v.is_finite(), "{cols}x{rows}: the field went non-finite");
                }
                for d in &flame.depth {
                    assert!(d.is_finite(), "{cols}x{rows}: a depth went non-finite");
                }
                assert!(flame.max_depth.is_finite() && flame.max_depth > 0.0);
            }
            assert_eq!(flame.cell(cols, 0), None, "a column past the grid returned a cell");
            assert_eq!(flame.cell(0, rows), None, "a row past the grid returned a cell");
        }
    }

    #[test]
    fn degenerate_grids_neither_panic_nor_paint() {
        // Nothing in the app asks for these today. They are one bad arithmetic
        // expression away in a caller that derives its grid from a window size, and
        // every stage here indexes neighbours: the dilation reaches sideways, the
        // distance transform reaches four ways, and the resampler divides by the
        // column count.
        for (cols, rows) in [(0usize, 0usize), (1, 1), (1, 40), (40, 1), (0, 30), (30, 0)] {
            let mut flame = OrganicAsciiFlame::new(cols, rows, 5);
            for _ in 0..20 {
                tick(&mut flame);
            }
            assert_eq!(flame.render_to_text().lines().count(), rows);
            assert!(flame.max_depth.is_finite() && flame.max_depth > 0.0);
            for v in flame.displayed_field() {
                assert!(v.is_finite(), "{cols}x{rows}: a non-finite cell");
            }
            assert_eq!(flame.cell(cols, 0), None);
        }
    }

    #[test]
    fn the_distance_transform_measures_depth_into_a_known_shape() {
        // The colour model rests entirely on this, so it is checked against a shape
        // whose answer is arithmetic rather than against the corpus. A solid block
        // eleven cells wide has depth 1 on its rim and 6 at its centre column.
        let mut flame = OrganicAsciiFlame::new(21, 21, 1);
        flame.boiled.fill(0.0);
        for y in 5..16 {
            for x in 5..16 {
                flame.boiled[y * 21 + x] = 1.0;
            }
        }
        flame.max_depth = 1.0;
        flame.measure_depth();
        assert_eq!(flame.depth[5 * 21 + 5], 1.0, "the corner of the block is not rim depth");
        assert_eq!(flame.depth[10 * 21 + 10], 6.0, "the centre of the block is not depth 6");
        assert_eq!(flame.depth[0], 0.0, "an unlit cell was given a depth");
        // And an empty field must not leave the normaliser at zero, which would make
        // every later depth infinite.
        flame.boiled.fill(0.0);
        flame.measure_depth();
        assert!(flame.max_depth > 0.0, "an empty field zeroed the depth normaliser");
    }
}


