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
pub const PAGE_FADE: f32 = 30.0;
/// How tall it is inside a small pane like a log tail.
pub const PANE_FADE: f32 = 12.0;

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
    let solid = Color32::from_rgba_unmultiplied(
        GROUND.r(),
        GROUND.g(),
        GROUND.b(),
        (235.0 * strength) as u8,
    );
    let (y_solid, y_clear) = if top {
        (rect.top(), rect.top() + height)
    } else {
        (rect.bottom(), rect.bottom() - height)
    };
    let mut mesh = Mesh::default();
    let v = |x: f32, y: f32, c: Color32| Vertex { pos: Pos2::new(x, y), uv: WHITE_UV, color: c };
    mesh.vertices.push(v(rect.left(), y_solid, solid));
    mesh.vertices.push(v(rect.right(), y_solid, solid));
    mesh.vertices.push(v(rect.right(), y_clear, Color32::TRANSPARENT));
    mesh.vertices.push(v(rect.left(), y_clear, Color32::TRANSPARENT));
    mesh.indices.extend([0, 1, 2, 0, 2, 3]);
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
