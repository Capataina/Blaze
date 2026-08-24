//! Soft edges for every scrolling surface.
//!
//! The owner's note: content vanishing at a scroll container's edge reads as a hard
//! cutoff, "items disappear immediately". The fix is one gradient strip at each edge
//! that only appears when there is actually content beyond it - the top fade tells
//! you there is more above, the bottom fade that there is more below, and their
//! absence tells you that you are at an end. Applied at EVERY scroll container in
//! the app by rule, page-scale and log-pane alike; this component existing is what
//! makes that a one-line obligation instead of five reimplementations.

use crate::theme::design_tokens::GROUND;
use egui::epaint::{Mesh, Vertex, WHITE_UV};
use egui::{Color32, Pos2, Rect, Ui};

/// How tall the fade strip is on a page-scale scroll.
///
/// 64, not the original 30: at 30pt with a near-opaque solid edge the strip read as
/// a hard slice with a one-line shadow — the owner's "the fade is in the wrong area"
/// screenshots show exactly that, content cut at the viewport with nothing that
/// reads as a fade. A taller, eased strip is what actually reads as dissolving.
pub const PAGE_FADE: f32 = 64.0;
/// How tall it is inside a small pane like a log tail.
pub const PANE_FADE: f32 = 16.0;

/// Draw the fades over a just-shown scroll area. Pass the `ScrollAreaOutput` the
/// `show` call returned; the fades appear only on edges with content beyond them.
pub fn fade_scroll_edges<T>(
    ui: &Ui,
    out: &egui::scroll_area::ScrollAreaOutput<T>,
    fade_height: f32,
) {
    let rect = out.inner_rect;
    let offset = out.state.offset.y;
    let max_offset = (out.content_size.y - rect.height()).max(0.0);
    let painter = ui.painter().clone();
    // The strip's own opacity eases in over the first few points of scroll, so the
    // fade arrives rather than popping on at offset one.
    let strength_top = (offset / 12.0).clamp(0.0, 1.0);
    let strength_bottom = ((max_offset - offset) / 12.0).clamp(0.0, 1.0);
    if strength_top > 0.0 {
        gradient_strip(&painter, rect, fade_height, true, strength_top);
    }
    if strength_bottom > 0.0 {
        gradient_strip(&painter, rect, fade_height, false, strength_bottom);
    }
}

fn gradient_strip(painter: &egui::Painter, rect: Rect, height: f32, top: bool, strength: f32) {
    // A quadratic profile rather than a linear two-stop: several vertex rows whose
    // alpha follows t², so the strip is dense right at the edge and dies off gently.
    // A linear ramp at high alpha read as a solid band with a shadow — visibly so
    // over the furnace glow at the window's bottom, where a flat GROUND strip
    // flattened the atmosphere into a detached grey bar (owner screenshot,
    // 2026-08-24). The eased tail keeps the backdrop's own colour alive under the
    // outer half of the strip.
    let alpha_at = |t: f32| {
        let eased = t * t;
        (220.0 * strength * eased) as u8
    };
    let colour_at = |t: f32| {
        Color32::from_rgba_unmultiplied(GROUND.r(), GROUND.g(), GROUND.b(), alpha_at(t))
    };
    let edge_y = if top { rect.top() } else { rect.bottom() };
    let direction = if top { 1.0 } else { -1.0 };
    const ROWS: usize = 6;
    let mut mesh = Mesh::default();
    let v = |x: f32, y: f32, c: Color32| Vertex { pos: Pos2::new(x, y), uv: WHITE_UV, color: c };
    for row in 0..=ROWS {
        // t runs 1.0 at the edge (densest) to 0.0 at the strip's inner end.
        let t = 1.0 - row as f32 / ROWS as f32;
        let y = edge_y + direction * height * (1.0 - t);
        let c = colour_at(t);
        mesh.vertices.push(v(rect.left(), y, c));
        mesh.vertices.push(v(rect.right(), y, c));
    }
    for row in 0..ROWS {
        let base = (row * 2) as u32;
        mesh.indices
            .extend([base, base + 1, base + 3, base, base + 3, base + 2]);
    }
    painter.add(egui::Shape::mesh(mesh));
}

#[cfg(test)]
mod tests {
    /// The strengths at the boundary conditions: no fade at an end, full fade once
    /// genuinely scrolled. Pure arithmetic on the same expressions the component uses.
    #[test]
    fn fades_only_appear_on_edges_with_content_beyond_them() {
        let strength = |offset: f32, max: f32| {
            (
                (offset / 12.0).clamp(0.0, 1.0),
                ((max - offset) / 12.0).clamp(0.0, 1.0),
            )
        };
        assert_eq!(strength(0.0, 500.0), (0.0, 1.0), "at the top only the bottom fades");
        assert_eq!(strength(500.0, 500.0), (1.0, 0.0), "at the bottom only the top fades");
        let (t, b) = strength(250.0, 500.0);
        assert!(t == 1.0 && b == 1.0, "mid-scroll both edges fade");
        assert_eq!(strength(0.0, 0.0), (0.0, 0.0), "an unscrollable fit fades nothing");
    }
}
