//! The ignition screen: the brand moment, shown once at launch.
//!
//! It no longer gates anything. When the lanes were real training runs it doubled as
//! a thermal warm-up, so that no comparison started cold. The app is an arithmetic
//! simulator now, so that job is gone and only the presentation remains, which is why
//! it is short and why clicking anywhere skips it.

use crate::theme::design_tokens::{
    BLAZE, DIM, FLAME_1, FLAME_2, FLAME_3, HAIRLINE, MUTED, TEXT, display, mono, with_opacity,
};
use crate::flame::draw_organic_ascii_flame::OrganicAsciiFlame;
use egui::{Align2, Color32, CornerRadius, Pos2, Rect, Sense, Ui, Vec2};

/// How long the settling line takes to fill, in seconds.
const IGNITION_SECONDS: f32 = 3.4;

pub struct IgnitionOverlay {
    flame: OrganicAsciiFlame,
    elapsed: f32,
    /// Runs 1.0 down to 0.0 once dismissed, driving the fade into the shell.
    fade: f32,
    dismissed: bool,
    settling_ms: f32,
}

impl Default for IgnitionOverlay {
    fn default() -> Self {
        Self::new()
    }
}

impl IgnitionOverlay {
    pub fn new() -> Self {
        Self {
            flame: OrganicAsciiFlame::new(46, 46, 0xB1A2E),
            elapsed: 0.0,
            fade: 1.0,
            dismissed: false,
            settling_ms: 41.9,
        }
    }

    /// True once the overlay has finished fading and should stop being drawn.
    pub fn finished(&self) -> bool {
        self.dismissed && self.fade <= 0.0
    }

    pub fn dismiss(&mut self) {
        self.dismissed = true;
    }

    /// Jumps straight to the finished state, bypassing both the settling line and the
    /// fade. `advance` only ever moves state by a clamped `dt`, so reaching "finished"
    /// through it costs dozens of calls; this is the O(1) version, for a caller that
    /// wants the page underneath rather than the launch moment. The offscreen
    /// screenshot instrument is the only caller: every page capture except one
    /// deliberately named "ignition" calls this before drawing a single frame.
    pub fn skip_immediately(&mut self) {
        self.elapsed = IGNITION_SECONDS;
        self.dismissed = true;
        self.fade = 0.0;
        self.settling_ms = 41.9 - 0.2;
    }

    pub fn advance(&mut self, dt: f32, reduced_motion: bool) {
        let dt = dt.clamp(0.0, 0.1);
        if reduced_motion {
            // Nothing animates, so there is nothing to watch: show it and move on.
            self.elapsed = IGNITION_SECONDS;
            self.dismissed = true;
            self.fade = 0.0;
            return;
        }
        self.flame.advance(dt);
        if self.dismissed {
            self.fade = (self.fade - dt / 0.55).max(0.0);
            return;
        }
        self.elapsed += dt;
        // The number converges toward the settled rate, which is the same 41.7 ms the
        // attention lane commits to. The screen is telling the truth in miniature.
        let progress = (self.elapsed / IGNITION_SECONDS).clamp(0.0, 1.0);
        self.settling_ms = 41.9 - 0.2 * progress;
        if self.elapsed >= IGNITION_SECONDS {
            self.dismissed = true;
        }
    }

    fn progress(&self) -> f32 {
        (self.elapsed / IGNITION_SECONDS).clamp(0.0, 1.0)
    }

    /// Draws the overlay. Returns true if the viewer clicked to skip.
    pub fn show(&mut self, ui: &mut Ui, screen: Rect) -> bool {
        let alpha = (self.fade * 255.0) as u8;
        if alpha == 0 {
            return false;
        }
        let painter = ui.painter_at(screen);
        painter.rect_filled(
            screen,
            CornerRadius::ZERO,
            Color32::from_rgba_unmultiplied(0x0B, 0x0C, 0x0E, alpha),
        );

        // The overlay's whole-screen fade, through the shared helper. This was one of
        // three private copies of the same alpha-multiply, and the only one that
        // already scaled the *source* alpha rather than overwriting it — which is the
        // behaviour `with_opacity` standardises on, because it is the one that composes
        // when a colour is faded twice.
        let dim = |c: Color32| with_opacity(c, self.fade);

        // A gentle radiating glow from each corner, so the launch screen owns its
        // whole canvas instead of floating in a black void. Painted before the flame
        // and the text so both sit on top of it. Bottom corners run slightly warmer
        // than the top pair, because the light source this screen implies is the
        // flame, and fire lights from below.
        draw_corner_glow(&painter, screen, self.fade);

        // Flame, centred, above the wordmark. The owner's verdict on the first
        // version was that the screen was too empty, so the flame takes half the
        // window's height rather than 40%, and the clamp's ceiling no longer cuts
        // it down on a large display.
        let flame_height = (screen.height() * 0.52).clamp(220.0, 560.0);
        let flame_size = self.flame.preferred_size(flame_height / self.flame.rows() as f32);
        // Centre the WHOLE stack (flame + wordmark + tagline + settling block), not
        // the flame alone: the first version of the scale-up centred the flame and
        // left a dead band under the text exactly as tall as everything added above.
        let text_block = 34.0 + 72.0 + 48.0 + 24.0 + 16.0 + 40.0;
        let stack_top = screen.center().y - (flame_height + text_block) / 2.0;
        let flame_rect = Rect::from_min_size(
            Pos2::new(screen.center().x - flame_size.x / 2.0, stack_top),
            Vec2::new(flame_size.x, flame_height),
        );
        self.flame.paint(&painter, flame_rect);

        let mut y = flame_rect.bottom() + 34.0;
        painter.text(
            Pos2::new(screen.center().x, y),
            Align2::CENTER_TOP,
            "B L A Z E",
            display(56.0),
            dim(TEXT),
        );
        y += 72.0;
        painter.text(
            Pos2::new(screen.center().x, y),
            Align2::CENTER_TOP,
            "contract-guarded adaptive kernel fusion",
            mono(14.5),
            dim(MUTED),
        );

        // The settling line and its bar.
        y += 48.0;
        let converging = if self.progress() < 0.5 { "diverging" } else { "converging" };
        painter.text(
            Pos2::new(screen.center().x, y),
            Align2::CENTER_TOP,
            format!(
                "step time settling: {:.1} ms · windows {converging}",
                self.settling_ms
            ),
            mono(12.5),
            dim(DIM),
        );
        y += 24.0;
        let bar = Rect::from_center_size(Pos2::new(screen.center().x, y), Vec2::new(460.0, 3.0));
        painter.rect_filled(bar, CornerRadius::same(2), dim(HAIRLINE));
        let filled = Rect::from_min_size(
            bar.min,
            Vec2::new(bar.width() * self.progress(), bar.height()),
        );
        // A three-stop wash along the bar, standing in for a gradient.
        let segments = 24;
        for i in 0..segments {
            let t = i as f32 / (segments - 1) as f32;
            let seg = Rect::from_min_size(
                Pos2::new(filled.left() + filled.width() * t, filled.top()),
                Vec2::new((filled.width() / segments as f32).max(1.0), filled.height()),
            );
            if seg.right() > filled.right() {
                break;
            }
            let colour = if t < 0.5 {
                crate::theme::design_tokens::lerp_colour(FLAME_3, FLAME_2, t * 2.0)
            } else {
                crate::theme::design_tokens::lerp_colour(FLAME_2, FLAME_1, (t - 0.5) * 2.0)
            };
            painter.rect_filled(seg, CornerRadius::ZERO, dim(colour));
        }
        y += 16.0;
        painter.text(
            Pos2::new(screen.center().x, y),
            Align2::CENTER_TOP,
            "click anywhere to skip",
            mono(10.0),
            dim(Color32::from_rgba_unmultiplied(BLAZE.r(), BLAZE.g(), BLAZE.b(), 110)),
        );

        // The whole screen is the skip target while the overlay is opaque enough to
        // be in the way. Once it is fading it stops swallowing clicks meant for the app.
        if !self.dismissed && self.fade > 0.5 {
            let response = ui.interact(screen, egui::Id::new("ignition-skip"), Sense::click());
            if response.clicked() {
                self.dismiss();
                return true;
            }
        }
        false
    }
}

/// A very gentle radial glow anchored in each corner of the screen: a triangle fan
/// whose corner vertex carries a faint flame tint and whose arc vertices are fully
/// transparent, so the rasteriser's own interpolation does the falloff. Bottom
/// corners run a touch warmer and stronger than the top pair. The strongest vertex
/// is under 6% opacity, which is the "very gentle" the owner asked for — this is
/// ambience, not a lightshow.
fn draw_corner_glow(painter: &egui::Painter, screen: Rect, fade: f32) {
    use egui::epaint::{Mesh, Vertex, WHITE_UV};
    let radius = screen.width().min(screen.height()) * 0.62;
    // (corner, x direction into the screen, y direction into the screen, tint, peak alpha)
    let corners = [
        (screen.left_top(), 1.0, 1.0, FLAME_3, 8.0),
        (screen.right_top(), -1.0, 1.0, FLAME_3, 8.0),
        (screen.left_bottom(), 1.0, -1.0, FLAME_2, 14.0),
        (screen.right_bottom(), -1.0, -1.0, FLAME_2, 14.0),
    ];
    for (corner, dx, dy, tint, peak) in corners {
        let alpha = (peak * fade) as u8;
        if alpha == 0 {
            continue;
        }
        let mut mesh = Mesh::default();
        mesh.vertices.push(Vertex {
            pos: corner,
            uv: WHITE_UV,
            color: Color32::from_rgba_unmultiplied(tint.r(), tint.g(), tint.b(), alpha),
        });
        // A quarter arc from one screen edge to the other, subdivided so the rim
        // reads as a curve rather than a chord.
        let steps = 12;
        for i in 0..=steps {
            let angle = std::f32::consts::FRAC_PI_2 * i as f32 / steps as f32;
            let pos = Pos2::new(
                corner.x + dx * radius * angle.cos(),
                corner.y + dy * radius * angle.sin(),
            );
            mesh.vertices.push(Vertex {
                pos,
                uv: WHITE_UV,
                color: Color32::TRANSPARENT,
            });
        }
        for i in 1..=steps {
            mesh.indices.extend([0, i as u32, i as u32 + 1]);
        }
        painter.add(egui::Shape::mesh(mesh));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_overlay_finishes_on_its_own_and_then_stays_finished() {
        let mut ig = IgnitionOverlay::new();
        let mut t = 0.0;
        while t < 10.0 {
            ig.advance(1.0 / 60.0, false);
            t += 1.0 / 60.0;
        }
        assert!(ig.finished(), "the ignition overlay never finished");
        ig.advance(1.0 / 60.0, false);
        assert!(ig.finished(), "the overlay came back after finishing");
    }

    #[test]
    fn skipping_early_still_fades_out_completely() {
        let mut ig = IgnitionOverlay::new();
        ig.advance(0.2, false);
        ig.dismiss();
        assert!(!ig.finished(), "dismissing skipped the fade entirely");
        for _ in 0..120 {
            ig.advance(1.0 / 60.0, false);
        }
        assert!(ig.finished(), "the overlay never faded out after being skipped");
    }

    #[test]
    fn reduced_motion_skips_the_whole_thing_immediately() {
        // With nothing animating there is nothing to watch, so holding the viewer on a
        // static splash for three seconds would be an obstacle rather than a moment.
        let mut ig = IgnitionOverlay::new();
        ig.advance(1.0 / 60.0, true);
        assert!(ig.finished());
    }

    #[test]
    fn the_settling_number_converges_toward_the_rate_the_lane_actually_commits_to() {
        let mut ig = IgnitionOverlay::new();
        let start = ig.settling_ms;
        for _ in 0..400 {
            ig.advance(1.0 / 60.0, false);
        }
        assert!(ig.settling_ms < start, "the settling number never moved");
        assert!(
            (ig.settling_ms - 41.7).abs() < 0.05,
            "settled at {} rather than near the lane's 41.7 ms",
            ig.settling_ms
        );
    }

    #[test]
    fn progress_is_bounded_even_after_a_long_stall() {
        let mut ig = IgnitionOverlay::new();
        ig.advance(1_000.0, false);
        assert!((0.0..=1.0).contains(&ig.progress()));
    }

    #[test]
    fn skip_immediately_finishes_in_one_call_with_no_fade() {
        let mut ig = IgnitionOverlay::new();
        assert!(!ig.finished(), "a fresh overlay must not already be finished");
        ig.skip_immediately();
        assert!(ig.finished(), "skip_immediately did not reach the finished state");
        // A further advance must not un-finish it, the same guarantee the natural
        // path already carries.
        ig.advance(1.0 / 60.0, false);
        assert!(ig.finished());
    }
}
