//! The background: a faint dot grid, a warm furnace glow breathing along the bottom
//! edge, and a handful of embers drifting upward.
//!
//! All three are painted behind everything else and none of them is interactive. They
//! are cheap by construction: the grid is a bounded loop of small circles, the glow is
//! a dozen concentric rounded rectangles, and there are two dozen embers. Under
//! reduced motion the glow holds still and the embers are not drawn at all.

use crate::theme::design_tokens::{FLAME_2, FLAME_3, GROUND, MUTED};
use egui::{Color32, CornerRadius, Painter, Pos2, Rect};

const DOT_PITCH: f32 = 26.0;
const EMBER_COUNT: usize = 24;

pub struct AtmosphereLayers {
    embers: Vec<DriftingEmber>,
    time: f32,
}

struct DriftingEmber {
    /// Normalised position, so a window resize does not teleport anything.
    x: f32,
    y: f32,
    speed: f32,
    radius: f32,
    phase: f32,
}

impl Default for AtmosphereLayers {
    fn default() -> Self {
        Self::new()
    }
}

impl AtmosphereLayers {
    pub fn new() -> Self {
        // Deterministic placement from a cheap hash rather than a random source: the
        // background looks the same on every launch, which is one less thing that can
        // differ between a screenshot and what someone else sees.
        let embers = (0..EMBER_COUNT)
            .map(|i| {
                let h = |k: u32| {
                    let mut v = (i as u32).wrapping_mul(2_654_435_761).wrapping_add(k * 40_503);
                    v ^= v >> 15;
                    v = v.wrapping_mul(2_246_822_519);
                    v ^= v >> 13;
                    (v & 0xFFFF) as f32 / 65_535.0
                };
                DriftingEmber {
                    x: h(1),
                    y: h(2),
                    speed: 0.008 + h(3) * 0.022,
                    radius: 0.5 + h(4) * 1.7,
                    phase: h(5) * std::f32::consts::TAU,
                }
            })
            .collect();
        Self { embers, time: 0.0 }
    }

    pub fn advance(&mut self, dt: f32) {
        let dt = dt.clamp(0.0, 0.25);
        self.time += dt;
        for ember in &mut self.embers {
            ember.y -= ember.speed * dt;
            ember.phase += dt * 0.6;
            if ember.y < -0.03 {
                ember.y = 1.03;
            }
        }
    }

    pub fn paint(&self, painter: &Painter, rect: Rect, reduced_motion: bool) {
        painter.rect_filled(rect, CornerRadius::ZERO, GROUND);
        self.paint_dot_grid(painter, rect);
        self.paint_furnace_glow(painter, rect, reduced_motion);
        if !reduced_motion {
            self.paint_embers(painter, rect);
        }
    }

    fn paint_dot_grid(&self, painter: &Painter, rect: Rect) {
        let colour = Color32::from_rgba_unmultiplied(MUTED.r(), MUTED.g(), MUTED.b(), 0x14);
        let mut y = rect.top() + DOT_PITCH * 0.5;
        while y < rect.bottom() {
            let mut x = rect.left() + DOT_PITCH * 0.5;
            while x < rect.right() {
                painter.circle_filled(Pos2::new(x, y), 0.8, colour);
                x += DOT_PITCH;
            }
            y += DOT_PITCH;
        }
    }

    /// A warm bloom at the bottom edge, built from stacked translucent bands rather
    /// than a real gradient, which egui's painter does not offer directly.
    fn paint_furnace_glow(&self, painter: &Painter, rect: Rect, reduced_motion: bool) {
        let breath = if reduced_motion {
            0.85
        } else {
            0.85 + 0.15 * (self.time * 0.78).sin()
        };
        let bands = 14;
        let height = rect.height() * 0.42;
        for i in 0..bands {
            let t = i as f32 / (bands - 1) as f32;
            let band = Rect::from_min_max(
                Pos2::new(rect.left(), rect.bottom() - height * (1.0 - t)),
                rect.right_bottom(),
            );
            let alpha = (10.0 * t * t * breath) as u8;
            let colour = crate::theme::design_tokens::lerp_colour(FLAME_2, FLAME_3, t);
            painter.rect_filled(
                band,
                CornerRadius::ZERO,
                Color32::from_rgba_unmultiplied(colour.r(), colour.g(), colour.b(), alpha),
            );
        }
    }

    fn paint_embers(&self, painter: &Painter, rect: Rect) {
        for ember in &self.embers {
            let sway = ember.phase.sin() * 14.0;
            let pos = Pos2::new(
                rect.left() + ember.x * rect.width() + sway,
                rect.top() + ember.y * rect.height(),
            );
            if !rect.contains(pos) {
                continue;
            }
            let alpha = (12.0 + 26.0 * ember.phase.sin().abs()) as u8;
            painter.circle_filled(
                pos,
                ember.radius,
                Color32::from_rgba_unmultiplied(FLAME_2.r(), FLAME_2.g(), FLAME_2.b(), alpha),
            );
        }
    }

    /// How often the background wants a repaint when nothing else is moving. Slow: the
    /// glow breathes over eight seconds and the embers crawl, so sixty frames a second
    /// would be spending a core on something nobody can see move.
    pub fn idle_repaint_interval() -> std::time::Duration {
        std::time::Duration::from_millis(60)
    }

    #[cfg(test)]
    fn ember_positions(&self) -> Vec<(f32, f32)> {
        self.embers.iter().map(|e| (e.x, e.y)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embers_wrap_around_rather_than_drifting_away_forever() {
        let mut a = AtmosphereLayers::new();
        for _ in 0..20_000 {
            a.advance(1.0 / 60.0);
        }
        for (x, y) in a.ember_positions() {
            assert!((-0.05..=1.05).contains(&y), "an ember escaped vertically to {y}");
            assert!((0.0..=1.0).contains(&x), "an ember escaped horizontally to {x}");
        }
    }

    #[test]
    fn the_background_is_identical_on_every_launch() {
        let a = AtmosphereLayers::new();
        let b = AtmosphereLayers::new();
        assert_eq!(a.ember_positions(), b.ember_positions());
    }

    #[test]
    fn a_long_stall_does_not_teleport_the_background() {
        let mut a = AtmosphereLayers::new();
        let before = a.ember_positions();
        a.advance(3_600.0);
        let after = a.ember_positions();
        for ((_, y0), (_, y1)) in before.iter().zip(after.iter()) {
            assert!((y0 - y1).abs() < 0.02, "an ember jumped from {y0} to {y1}");
        }
    }
}
