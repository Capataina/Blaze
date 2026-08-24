//! The organic ASCII flame: the brand moment on the ignition screen, and a small
//! version in the corner of the navigation rail.
//!
//! **What it deliberately is not.** A cellular fire simulation reads as exhaust,
//! rising in columns. A pure parametric teardrop reads as a symmetric blob, which
//! is a logo rather than a flame. This is the third thing: a layered teardrop
//! whose outline is displaced by value noise, with a *different* noise stream on
//! each side so the silhouette is never symmetric, plus side tongues that grow,
//! lean out and tear off into embers.
//!
//! The layer structure follows the flame emoji rather than physics: a deep red
//! rim, an orange body, an amber middle and a pale core, painted outer first so
//! the core wins the cell it lands in.
//!
//! **Verifying it.** Nothing here can be checked by looking at a screenshot in a
//! test, but almost every property that matters is arithmetic on the field the
//! renderer already computes: the sides differ, the layers nest, the shape moves,
//! and the same seed gives the same frame. Those are the tests at the bottom.
//! Visual *quality* remains a human judgement; visual *correctness* does not.

use crate::design_tokens::{FLAME_0, FLAME_1, FLAME_2, FLAME_GLYPHS, flame_ramp};

/// Indices into [`FLAME_GLYPHS`], which is `[' ', '˙', ':', '^', '▒', '▓', '█']`.
/// Naming them here keeps the ramp the single source of every character the flame
/// draws, so the font check in `design_tokens` covers this module too.
const GLYPH_SPARK_FAINT: usize = 1;
const GLYPH_SPARK_MID: usize = 2;
const GLYPH_SPARK_BRIGHT: usize = 3;
const GLYPH_SOFT: usize = 4;
const GLYPH_BODY: usize = 5;
const GLYPH_SOLID: usize = 6;
use egui::{Align2, Color32, FontId, Painter, Pos2, Rect};

/// One painted character cell.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FlameCell {
    pub glyph: char,
    pub colour: Color32,
}

/// A nested shell of the flame, from the outside in.
#[derive(Clone, Copy)]
struct Layer {
    /// Height scale: how far up the teardrop this shell reaches.
    scale: f32,
    /// How far the shell is lifted off the base, so the shells nest rather than stack.
    lift: f32,
    colour: Color32,
    glyph_index: usize,
}

const LAYERS: [Layer; 3] = [
    Layer { scale: 1.00, lift: 0.00, colour: FLAME_2, glyph_index: GLYPH_BODY },
    Layer { scale: 0.66, lift: 0.05, colour: FLAME_1, glyph_index: GLYPH_BODY },
    Layer { scale: 0.38, lift: 0.09, colour: FLAME_0, glyph_index: GLYPH_SOLID },
];

/// A lick of flame leaning off one side, which grows, detaches and becomes an ember.
#[derive(Clone, Copy)]
struct SideTongue {
    /// -1 for the left side, +1 for the right. A tongue belongs to one side only,
    /// which is half of why the silhouette never looks mirrored.
    side: f32,
    /// Height at which the tongue bulges, drifting upward across its life.
    base_height: f32,
    /// How tall a slice of the outline it affects.
    width: f32,
    /// 0 to 1 across one life: born, grows, leans out, tears off.
    phase: f32,
    speed: f32,
    reach: f32,
}

#[derive(Clone, Copy)]
struct Ember {
    x: f32,
    y: f32,
    rise: f32,
    life: f32,
    drift: f32,
}

/// The flame's field, and everything needed to advance it.
pub struct OrganicAsciiFlame {
    cols: usize,
    rows: usize,
    cells: Vec<Option<FlameCell>>,
    time: f32,
    /// Real seconds banked toward the next field update.
    accumulator: f32,
    tongues: Vec<SideTongue>,
    embers: Vec<Ember>,
    seed: u32,
}

/// The field is rebuilt at this rate regardless of the display's frame rate. Fire
/// drawn in character cells reads better slow: at 60 fps the glyph churn is noise.
const FIELD_UPDATES_PER_SECOND: f32 = 20.0;

impl OrganicAsciiFlame {
    pub fn new(cols: usize, rows: usize, seed: u32) -> Self {
        let tongues = (0..3)
            .map(|i| SideTongue {
                side: if i % 2 == 0 { -1.0 } else { 1.0 },
                base_height: 0.22 + 0.2 * i as f32,
                width: 0.10 + 0.04 * i as f32,
                phase: i as f32 / 3.0,
                speed: 0.22 + 0.07 * i as f32,
                reach: 0.10 + 0.03 * i as f32,
            })
            .collect();
        let mut flame = Self {
            cols,
            rows,
            cells: vec![None; cols * rows],
            time: 0.0,
            accumulator: 0.0,
            tongues,
            embers: Vec::new(),
            seed,
        };
        flame.rebuild_field();
        flame
    }

    pub fn cols(&self) -> usize {
        self.cols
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

    /// Advances by real elapsed seconds, rebuilding the field only when a slot is
    /// due. Called every frame; does work twenty times a second.
    pub fn advance(&mut self, dt_seconds: f32) {
        // A long stall (the window was hidden, the machine slept) must not cause a
        // burst of catch-up frames, so the step is capped rather than accumulated.
        self.accumulator += dt_seconds.clamp(0.0, 0.25);
        let slot = 1.0 / FIELD_UPDATES_PER_SECOND;
        let mut updated = false;
        while self.accumulator >= slot {
            self.accumulator -= slot;
            self.time += slot;
            self.step_tongues_and_embers(slot);
            updated = true;
        }
        if updated {
            self.rebuild_field();
        }
    }

    fn step_tongues_and_embers(&mut self, dt: f32) {
        let time = self.time;
        let seed = self.seed;
        let mut born: Vec<Ember> = Vec::new();
        for (i, tongue) in self.tongues.iter_mut().enumerate() {
            tongue.phase += tongue.speed * dt;
            if tongue.phase >= 1.0 {
                // Tear-off: the tongue detaches, leaves an ember where its tip was,
                // and is reborn lower down with a fresh size and side.
                born.push(Ember {
                    x: tongue.side * 0.30,
                    y: tongue.base_height + 0.08,
                    // Fast enough to clear the body within its life. An ember that
                    // never escapes the silhouette is never drawn, because embers
                    // are suppressed wherever the flame already paints.
                    rise: 0.55 + 0.30 * value_noise(time * 3.1, i as f32, seed ^ 0x51),
                    life: 1.0,
                    drift: (value_noise(time * 2.3, i as f32 * 3.0, seed ^ 0x77) - 0.5) * 0.4,
                });
                tongue.phase -= 1.0;
                let r = value_noise(time * 5.0 + i as f32 * 7.0, 0.0, seed ^ 0x9E);
                tongue.side = if r < 0.5 { -1.0 } else { 1.0 };
                tongue.base_height = 0.18 + 0.5 * value_noise(time * 4.0, i as f32, seed ^ 0x1D);
                tongue.width = 0.08 + 0.06 * r;
                tongue.reach = 0.08 + 0.07 * value_noise(time * 6.0, i as f32 * 2.0, seed ^ 0x33);
            } else {
                // While alive it climbs, which is what makes the lick look like it is
                // being carried up rather than bulging in place.
                tongue.base_height += 0.10 * dt;
            }
        }
        self.embers.extend(born);
        for ember in &mut self.embers {
            ember.y += ember.rise * dt;
            ember.x += ember.drift * dt;
            ember.life -= dt * 0.55;
        }
        self.embers.retain(|e| e.life > 0.0 && e.y < 1.35);
    }

    /// Half-width of one layer's outline on one side, at normalised height `h`.
    ///
    /// `side` is -1 for left and +1 for right, and each side draws from its own
    /// noise stream. That single decision is what stops the flame being a mirror
    /// of itself, which is the thing that makes a parametric flame read as a logo.
    fn layer_half_width(&self, layer_index: usize, h: f32, side: f32) -> Option<f32> {
        let layer = LAYERS[layer_index];
        let hh = (h + layer.lift) / layer.scale;
        if !(0.0..=1.0).contains(&hh) {
            return None;
        }
        let base = teardrop_radius(hh) * layer.scale;

        // Two octaves of value noise in height and time: the first makes the side
        // breathe in long slow bulges, the second adds the ragged edge.
        let stream = if side < 0.0 { self.seed } else { self.seed ^ 0xA5A5_5A5A };
        // Sampling with height and time moving *against* each other makes the
        // ripples travel up the outline instead of pulsing in place, which is most
        // of what separates flame from a breathing blob.
        let coarse = value_noise(hh * 2.9 - self.time * 0.85, self.time * 0.30, stream) * 2.0 - 1.0;
        let fine = value_noise(hh * 8.2 - self.time * 1.60, self.time * 0.70, stream ^ 0x2B) * 2.0 - 1.0;
        // The belly breathes too, rather than only the upper half: scaling the whole
        // displacement by height leaves the widest part of the flame perfectly smooth.
        let mut warp = 1.0 + 0.30 * coarse * (0.35 + 0.65 * hh) + 0.15 * fine;

        // Tongues only push out the side they belong to.
        for tongue in &self.tongues {
            if tongue.side * side <= 0.0 {
                continue;
            }
            let d = (hh - tongue.base_height) / tongue.width;
            let bulge = (-d * d).exp();
            // Amplitude rises then falls across the tongue's life, so it grows out
            // and is pulled thin before it tears off.
            let amplitude = (std::f32::consts::PI * tongue.phase).sin().max(0.0);
            warp += tongue.reach * bulge * amplitude / base.max(0.02);
        }
        let own = (base * warp).max(0.0);
        // An inner shell can never be wider than the shell that contains it. Nothing
        // else guarantees that: each side draws from its own noise stream and each
        // layer scales the tongue bulge by its own base width, so the two can cross.
        Some(match layer_index {
            0 => own,
            _ => own.min(self.layer_half_width(layer_index - 1, h, side).unwrap_or(0.0)),
        })
    }

    fn rebuild_field(&mut self) {
        for cell in self.cells.iter_mut() {
            *cell = None;
        }
        let sway = (self.time * 0.9).sin() * 0.045 + (self.time * 2.3).sin() * 0.018;

        for y in 0..self.rows {
            let h = 1.0 - (y as f32 / (self.rows.saturating_sub(1).max(1)) as f32);
            for x in 0..self.cols {
                let nx = (x as f32 / (self.cols.saturating_sub(1).max(1)) as f32) - 0.5;
                // Inner layers win, so they are tested last and overwrite.
                for layer_index in 0..LAYERS.len() {
                    let centre = sway * h * h;
                    let offset = nx - centre;
                    let side = if offset < 0.0 { -1.0 } else { 1.0 };
                    let Some(half) = self.layer_half_width(layer_index, h, side) else {
                        continue;
                    };
                    if half <= 0.0 || offset.abs() > half {
                        continue;
                    }
                    let layer = LAYERS[layer_index];
                    let edge = offset.abs() / half;
                    // The outermost shell's rim cools to deep red, which is what gives
                    // the silhouette an edge instead of a hard orange cut.
                    let (glyph, colour) = if edge > 0.90 {
                        // The outermost rim cools along the ramp rather than switching
                        // to one flat red, which is what gives the silhouette an edge
                        // that looks like burning gas instead of a cut-out.
                        let rim = if layer_index == 0 {
                            flame_ramp(0.10 + 3.0 * (1.0 - edge).clamp(0.0, 0.10))
                        } else {
                            layer.colour
                        };
                        (FLAME_GLYPHS[GLYPH_SOFT], rim)
                    } else if edge > 0.72 {
                        (FLAME_GLYPHS[GLYPH_BODY], layer.colour)
                    } else {
                        (FLAME_GLYPHS[layer.glyph_index], layer.colour)
                    };
                    self.cells[y * self.cols + x] = Some(FlameCell { glyph, colour });
                }
            }
        }
        self.place_embers();
    }

    fn place_embers(&mut self) {
        for i in 0..self.embers.len() {
            let ember = self.embers[i];
            let col = ((ember.x + 0.5) * self.cols as f32).round();
            let row = ((1.0 - ember.y) * self.rows as f32).round();
            if col < 0.0 || row < 0.0 {
                continue;
            }
            let (col, row) = (col as usize, row as usize);
            if col >= self.cols || row >= self.rows {
                continue;
            }
            // An ember never paints over the body; it is only visible in clear air.
            if self.cells[row * self.cols + col].is_some() {
                continue;
            }
            let glyph = FLAME_GLYPHS[if ember.life > 0.66 {
                GLYPH_SPARK_BRIGHT
            } else if ember.life > 0.33 {
                GLYPH_SPARK_MID
            } else {
                GLYPH_SPARK_FAINT
            }];
            // An ember cools as it dies, which is the ramp doing exactly its job.
            let colour = flame_ramp(0.15 + 0.45 * ember.life);
            self.cells[row * self.cols + col] = Some(FlameCell { glyph, colour });
        }
    }

    /// Paints the field into `rect`, sizing cells to fit and oversizing glyphs so
    /// hot regions read as solid mass rather than a grid of separate characters.
    pub fn paint(&self, painter: &Painter, rect: Rect) {
        let cell_w = rect.width() / self.cols as f32;
        let cell_h = rect.height() / self.rows as f32;
        let font = FontId::monospace(cell_h * 1.5);
        for y in 0..self.rows {
            for x in 0..self.cols {
                let Some(cell) = self.cells[y * self.cols + x] else {
                    continue;
                };
                if cell.glyph == ' ' {
                    continue;
                }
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
}

/// The teardrop outline: a circular belly below the widest point, easing into a
/// cosine taper above it. The taper matters: a power curve draws a pyramid, and a
/// cosine gives the convex sides that pinch into a tip.
fn teardrop_radius(h: f32) -> f32 {
    const WIDEST_AT: f32 = 0.34;
    const RADIUS: f32 = 0.360;
    if h < WIDEST_AT {
        let dy = WIDEST_AT - h;
        (RADIUS * RADIUS - dy * dy).max(0.0).sqrt()
    } else {
        let v = (h - WIDEST_AT) / (1.0 - WIDEST_AT);
        let taper = (v * std::f32::consts::FRAC_PI_2).cos().max(0.0);
        RADIUS * taper.powf(1.15)
    }
}

/// Integer hash to a unit float. Cheap, deterministic, and identical on every run,
/// which is what lets the flame be tested at all.
fn hash_to_unit(x: i32, y: i32, seed: u32) -> f32 {
    let mut h = (x as u32)
        .wrapping_mul(374_761_393)
        .wrapping_add((y as u32).wrapping_mul(668_265_263))
        .wrapping_add(seed.wrapping_mul(2_654_435_761));
    h ^= h >> 13;
    h = h.wrapping_mul(1_274_126_177);
    h ^= h >> 16;
    (h & 0x00FF_FFFF) as f32 / 16_777_215.0
}

/// Two-dimensional value noise in [0, 1], smoothstep-interpolated so the outline
/// undulates rather than stepping between lattice points.
fn value_noise(x: f32, y: f32, seed: u32) -> f32 {
    let (x0, y0) = (x.floor(), y.floor());
    let (fx, fy) = (x - x0, y - y0);
    let smooth = |t: f32| t * t * (3.0 - 2.0 * t);
    let (sx, sy) = (smooth(fx), smooth(fy));
    let (xi, yi) = (x0 as i32, y0 as i32);
    let a = hash_to_unit(xi, yi, seed);
    let b = hash_to_unit(xi + 1, yi, seed);
    let c = hash_to_unit(xi, yi + 1, seed);
    let d = hash_to_unit(xi + 1, yi + 1, seed);
    let top = a + (b - a) * sx;
    let bottom = c + (d - c) * sx;
    top + (bottom - top) * sy
}

#[cfg(test)]
mod tests {
    use super::*;

    fn advanced(seconds: f32) -> OrganicAsciiFlame {
        let mut f = OrganicAsciiFlame::new(46, 50, 0xB1A2E);
        // Advance in real frame-sized slices so the tongue lifecycle actually runs.
        let mut t = 0.0;
        while t < seconds {
            f.advance(1.0 / 60.0);
            t += 1.0 / 60.0;
        }
        f
    }

    fn occupied(f: &OrganicAsciiFlame) -> usize {
        (0..f.rows())
            .flat_map(|y| (0..f.cols()).map(move |x| (x, y)))
            .filter(|(x, y)| f.cell(*x, *y).is_some())
            .count()
    }

    #[test]
    fn the_flame_is_never_left_right_symmetric() {
        // The whole point of running a separate noise stream per side. A symmetric
        // silhouette is the failure this guards, and it is the one that reads as a
        // logo rather than a flame.
        let f = advanced(2.0);
        let mut asymmetric_rows = 0;
        for y in 0..f.rows() {
            let left: Vec<bool> = (0..f.cols() / 2).map(|x| f.cell(x, y).is_some()).collect();
            let right: Vec<bool> = (0..f.cols() / 2)
                .map(|x| f.cell(f.cols() - 1 - x, y).is_some())
                .collect();
            if left != right {
                asymmetric_rows += 1;
            }
        }
        assert!(
            asymmetric_rows > f.rows() / 5,
            "only {asymmetric_rows} of {} rows differ side to side; the flame is mirrored",
            f.rows()
        );
    }

    #[test]
    fn the_layers_nest_from_the_outside_in() {
        // Every inner shell must be narrower than the shell containing it at the same
        // height, or the core paints outside the body and the flame reads as a smear.
        let f = advanced(1.5);
        let mut checked = 0;
        for i in 0..=20 {
            let h = i as f32 / 20.0;
            for side in [-1.0, 1.0] {
                let outer = f.layer_half_width(0, h, side);
                let mid = f.layer_half_width(1, h, side);
                let core = f.layer_half_width(2, h, side);
                if let (Some(o), Some(m)) = (outer, mid) {
                    assert!(m <= o + 1e-3, "mid ({m}) escaped outer ({o}) at h={h}");
                    checked += 1;
                }
                if let (Some(m), Some(c)) = (mid, core) {
                    assert!(c <= m + 1e-3, "core ({c}) escaped mid ({m}) at h={h}");
                }
            }
        }
        assert!(checked > 10, "the nesting check never found overlapping layers to compare");
    }

    #[test]
    fn the_flame_actually_moves() {
        let a = advanced(0.5);
        let b = advanced(2.5);
        let differing = (0..a.rows())
            .flat_map(|y| (0..a.cols()).map(move |x| (x, y)))
            .filter(|(x, y)| a.cell(*x, *y) != b.cell(*x, *y))
            .count();
        assert!(differing > 20, "only {differing} cells changed in two seconds; the flame is static");
    }

    #[test]
    fn one_frame_of_time_is_a_small_change_rather_than_a_new_flame() {
        // Fire that re-rolls every cell each frame reads as static noise, not flame.
        let a = advanced(1.0);
        let b = advanced(1.0 + 1.0 / 20.0);
        let changed = (0..a.rows())
            .flat_map(|y| (0..a.cols()).map(move |x| (x, y)))
            .filter(|(x, y)| a.cell(*x, *y) != b.cell(*x, *y))
            .count();
        let total = a.rows() * a.cols();
        assert!(changed > 0, "a whole field update changed nothing");
        assert!(
            changed < total / 4,
            "{changed} of {total} cells changed in one update; that is noise, not fire"
        );
    }

    #[test]
    fn the_same_seed_gives_the_same_flame() {
        let a = advanced(1.3);
        let b = advanced(1.3);
        for y in 0..a.rows() {
            for x in 0..a.cols() {
                assert_eq!(a.cell(x, y), b.cell(x, y), "flame diverged at {x},{y}");
            }
        }
    }

    #[test]
    fn different_seeds_give_different_flames() {
        let mut a = OrganicAsciiFlame::new(30, 34, 1);
        let mut b = OrganicAsciiFlame::new(30, 34, 2);
        for _ in 0..60 {
            a.advance(1.0 / 60.0);
            b.advance(1.0 / 60.0);
        }
        let differing = (0..a.rows())
            .flat_map(|y| (0..a.cols()).map(move |x| (x, y)))
            .filter(|(x, y)| a.cell(*x, *y) != b.cell(*x, *y))
            .count();
        assert!(differing > 10, "two seeds produced near-identical flames");
    }

    #[test]
    fn every_painted_glyph_is_one_the_bundled_font_can_draw() {
        let f = advanced(3.0);
        for y in 0..f.rows() {
            for x in 0..f.cols() {
                if let Some(cell) = f.cell(x, y) {
                    assert!(
                        FLAME_GLYPHS.contains(&cell.glyph),
                        "flame drew {:?}, which is outside the verified glyph ramp",
                        cell.glyph
                    );
                }
            }
        }
    }

    #[test]
    fn the_flame_stays_inside_its_grid_and_leaves_the_corners_clear() {
        // A teardrop that fills its bounding box is a rectangle. The base corners in
        // particular must be empty, or the silhouette has no shape at all.
        let f = advanced(2.0);
        let bottom = f.rows() - 1;
        assert!(f.cell(0, bottom).is_none(), "the flame reaches its bottom-left corner");
        assert!(f.cell(f.cols() - 1, bottom).is_none(), "the flame reaches its bottom-right corner");
        let filled = occupied(&f);
        let total = f.rows() * f.cols();
        assert!(filled > total / 12, "the flame is nearly empty: {filled} of {total}");
        assert!(filled < total / 2, "the flame fills its box: {filled} of {total}");
    }

    #[test]
    fn a_long_stall_does_not_cause_a_burst_of_catch_up_updates() {
        // The window being hidden or the machine sleeping must not spend a second of
        // CPU replaying every skipped field update on the next frame.
        let mut f = OrganicAsciiFlame::new(20, 22, 7);
        let before = f.time;
        f.advance(600.0);
        assert!(f.time - before <= 0.3, "a ten-minute stall advanced the flame by {}", f.time - before);
    }

    #[test]
    fn a_degenerate_grid_does_not_divide_by_zero_or_panic() {
        for (c, r) in [(1, 1), (1, 20), (20, 1), (2, 2)] {
            let mut f = OrganicAsciiFlame::new(c, r, 3);
            f.advance(0.5);
            assert!(f.cell(0, 0).is_some() || f.cell(0, 0).is_none());
        }
    }

    #[test]
    fn value_noise_stays_in_range_and_is_smooth_between_lattice_points() {
        let mut previous = value_noise(0.0, 0.0, 9);
        let mut max_jump: f32 = 0.0;
        for i in 1..400 {
            let v = value_noise(i as f32 * 0.02, 0.5, 9);
            assert!((0.0..=1.0).contains(&v), "noise escaped its range: {v}");
            max_jump = max_jump.max((v - previous).abs());
            previous = v;
        }
        assert!(max_jump < 0.25, "noise jumped {max_jump} between adjacent samples; it is not smooth");
    }

    #[test]
    fn the_teardrop_has_a_round_belly_and_a_pinched_tip() {
        assert!(teardrop_radius(0.0) < teardrop_radius(0.34), "the base is not tapered");
        assert!(teardrop_radius(1.0) < 0.01, "the tip is not pinched");
        // The widest point is at the belly, not at the base or the tip.
        let widest = (0..=100)
            .map(|i| (i as f32 / 100.0, teardrop_radius(i as f32 / 100.0)))
            .fold((0.0f32, 0.0f32), |acc, x| if x.1 > acc.1 { x } else { acc });
        assert!((widest.0 - 0.34).abs() < 0.06, "the widest point is at h={}", widest.0);
    }
}

#[cfg(test)]
mod regression_tests {
    use super::*;

    #[test]
    fn the_outline_is_finite_everywhere_including_exactly_at_the_tip() {
        // Found by the belly-and-tip test rather than by reading the code. In f32,
        // cos(FRAC_PI_2) is about -4.4e-8 rather than zero, and a negative base under
        // a fractional exponent is NaN. NaN fails every comparison, so the inside
        // test `offset.abs() > half` was false for every cell in the tip row and the
        // whole row painted solid. The taper is clamped at zero now.
        for i in 0..=1000 {
            let h = i as f32 / 1000.0;
            let r = teardrop_radius(h);
            assert!(r.is_finite(), "teardrop_radius({h}) was {r}");
            assert!(r >= 0.0, "teardrop_radius({h}) was negative: {r}");
        }
        assert!(teardrop_radius(1.0).is_finite());
        // And the same guarantee through the full layered path, where a NaN would
        // have reached the inside test.
        let f = OrganicAsciiFlame::new(24, 26, 5);
        for i in 0..=200 {
            let h = i as f32 / 200.0;
            for side in [-1.0, 1.0] {
                for layer in 0..LAYERS.len() {
                    if let Some(w) = f.layer_half_width(layer, h, side) {
                        assert!(w.is_finite(), "layer {layer} half width was {w} at h={h}");
                    }
                }
            }
        }
    }

    /// Renders the current field as plain text. Used by `--flame-preview`, which is
    /// how a change to the geometry gets looked at without opening a window.
    pub fn render_to_text(f: &OrganicAsciiFlame) -> String {
        let mut out = String::new();
        for y in 0..f.rows() {
            for x in 0..f.cols() {
                out.push(f.cell(x, y).map(|c| c.glyph).unwrap_or(' '));
            }
            out.push('\n');
        }
        out
    }

    #[test]
    fn the_text_preview_shows_a_shape_that_is_wider_low_than_high() {
        // The cheapest possible check that this is a flame rather than a column:
        // the belly must carry more filled cells than the tip.
        let mut f = OrganicAsciiFlame::new(40, 44, 11);
        for _ in 0..120 {
            f.advance(1.0 / 60.0);
        }
        let text = render_to_text(&f);
        let rows: Vec<&str> = text.lines().collect();
        let width = |r: &str| r.chars().filter(|c| *c != ' ').count();
        let tip: usize = rows[..rows.len() / 4].iter().map(|r| width(r)).sum();
        let belly: usize = rows[rows.len() / 2..3 * rows.len() / 4].iter().map(|r| width(r)).sum();
        assert!(belly > tip * 2, "belly {belly} is not clearly wider than tip {tip}");
    }
}

/// Renders a flame field as plain text, for the `--flame-preview` command.
pub fn preview_as_text(cols: usize, rows: usize, seed: u32, seconds: f32) -> String {
    let mut f = OrganicAsciiFlame::new(cols, rows, seed);
    let mut t = 0.0;
    while t < seconds {
        f.advance(1.0 / 60.0);
        t += 1.0 / 60.0;
    }
    let mut out = String::new();
    for y in 0..f.rows() {
        for x in 0..f.cols() {
            out.push(f.cell(x, y).map(|c| c.glyph).unwrap_or(' '));
        }
        out.push('\n');
    }
    out
}

#[cfg(test)]
mod ember_tests {
    use super::*;

    #[test]
    fn tongues_tear_off_into_embers_that_reach_clear_air() {
        // Three things have to line up for an ember to be seen at all: a tongue has to
        // complete its life, the ember has to rise fast enough to clear the silhouette
        // before its life runs out, and it has to land on a cell the body is not
        // already painting. The first version failed the second condition silently,
        // so embers were born on schedule and never once drew.
        let mut f = OrganicAsciiFlame::new(46, 40, 0xB1A2E);
        let mut born = 0;
        let mut drawn_cell_frames = 0;
        let mut t = 0.0;
        while t < 12.0 {
            let before = f.embers.len();
            f.advance(1.0 / 60.0);
            born += f.embers.len().saturating_sub(before);
            drawn_cell_frames += (0..f.rows())
                .flat_map(|y| (0..f.cols()).map(move |x| (x, y)))
                .filter(|(x, y)| {
                    f.cell(*x, *y)
                        .map(|c| matches!(c.glyph, '^' | ':' | '\u{2d9}'))
                        .unwrap_or(false)
                })
                .count();
            t += 1.0 / 60.0;
        }
        assert!(born >= 4, "only {born} tongues tore off in twelve seconds");
        assert!(
            drawn_cell_frames > 30,
            "embers were born but only drew {drawn_cell_frames} cell-frames, so they never escaped the body"
        );
    }

    #[test]
    fn embers_never_paint_over_the_body() {
        // An ember drawn inside the silhouette reads as a hole punched in the flame.
        let mut f = OrganicAsciiFlame::new(40, 36, 0x2E);
        for _ in 0..600 {
            f.advance(1.0 / 60.0);
        }
        for y in 0..f.rows() {
            for x in 0..f.cols() {
                if let Some(cell) = f.cell(x, y) {
                    if matches!(cell.glyph, '^' | ':' | '\u{2d9}') {
                        // An ember cell must have empty neighbours on at least one side,
                        // which is what "in clear air" means on a grid.
                        let left = x > 0 && f.cell(x - 1, y).is_some();
                        let right = x + 1 < f.cols() && f.cell(x + 1, y).is_some();
                        assert!(!(left && right), "ember at {x},{y} is embedded in the body");
                    }
                }
            }
        }
    }
}
