//! Buttons, in the mock's three treatments: `.btn`, `.btn.primary` and
//! `.controls .btn`.
//!
//! `ui.button()` draws whatever egui's own `Visuals` say, tuned only lightly by
//! `design_tokens::install` — a translucent grey rectangle with a hairline border.
//! That is not the mock: `.btn` is a bordered panel-fill box that brightens to Blaze
//! on hover, and `.btn.primary` is a vertical orange gradient with near-black bold
//! text. `egui::RectShape` fills with one solid `Color32`, so there is no way to ask
//! it for a gradient — the primary variant tessellates its own rounded rect into a
//! [`egui::Mesh`] and colours each vertex by its `y`, which is the only surface egui
//! offers that can paint one.

use crate::theme::design_tokens::{
    BLAZE, BUTTON_PRIMARY_BOTTOM, BUTTON_PRIMARY_TEXT, BUTTON_PRIMARY_TOP, BUTTON_RADIUS,
    HAIRLINE, PANEL, TEXT, display_medium, lerp_colour, with_opacity,
};
use crate::components::ease_hover::hover_t;
use egui::{
    Align2, Color32, CornerRadius, Mesh, Pos2, Rect, Response, Sense, Shape, Stroke, StrokeKind,
    Ui, Vec2,
};

/// Which of the mock's three button treatments to draw.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ButtonKind {
    /// `.btn`: panel fill, hairline border that brightens to Blaze on hover.
    Secondary,
    /// `.btn.primary`: the vertical orange gradient, transparent border, near-black
    /// bold text. Reserved for the one call to action a page most wants pressed.
    Primary,
    /// `.controls .btn`: the same bordered treatment as `Secondary`, at the transport
    /// row's tighter `padding:7px 14px; font-size:12.5px`.
    Compact,
}

impl ButtonKind {
    fn padding(self) -> Vec2 {
        match self {
            ButtonKind::Compact => Vec2::new(14.0, 7.0),
            ButtonKind::Secondary | ButtonKind::Primary => Vec2::new(20.0, 12.0),
        }
    }

    fn font_size(self) -> f32 {
        match self {
            ButtonKind::Compact => 12.5,
            ButtonKind::Secondary | ButtonKind::Primary => 14.5,
        }
    }
}

/// The vertical space a button of this kind occupies, derived from the font metrics
/// the button will actually use.
///
/// **A caller that needs to reserve room for a button must ask for this rather than
/// asserting a constant.** The lane reserved a hardcoded 40pt for its transport row,
/// which was true for as long as the app drew in Ubuntu-Light and stopped being true
/// the moment the bundled faces landed: Space Grotesk's row height at 12.5pt is taller,
/// the row grew past its reserve, and the whole row was pushed 2pt off the bottom of a
/// 1080x720 window with the rail open — the one size the lane has no slack at. Nothing
/// errored; the controls simply were not on screen. This is the same class as the
/// legend that reserved its width by formula and under-reserved it, on the other axis.
pub fn button_height(ui: &Ui, kind: ButtonKind) -> f32 {
    let font = display_medium(kind.font_size());
    let row = ui.painter().fonts_mut(|f| f.row_height(&font));
    row + kind.padding().y * 2.0
}

/// Draws one button and returns its response, so a caller reads `.clicked()` exactly
/// as it would from `ui.button()`.
pub fn draw_button(ui: &mut Ui, label: &str, kind: ButtonKind) -> Response {
    let font = display_medium(kind.font_size());
    let padding = kind.padding();
    let text_size = ui
        .painter()
        .layout_no_wrap(label.to_owned(), font.clone(), Color32::WHITE)
        .size();
    let size = Vec2::new(text_size.x + padding.x * 2.0, text_size.y + padding.y * 2.0);
    let (rect, response) = ui.allocate_exact_size(size, Sense::click());

    if ui.is_rect_visible(rect) {
        // The hover is a continuous `0..=1` rather than a boolean, so the lift, the
        // border warmth and the glow all *arrive* instead of appearing between two
        // frames. Every one of the three was previously an `if hovered` branch, which
        // is the mock's `transition:.18s` dropped entirely rather than approximated.
        let warmth = hover_t(ui, response.id.with("hover"), response.hovered());
        // `.btn:hover{transform:translateY(-1px)}`. Purely a paint offset — the
        // interactive rect (and therefore the click target) does not move, so a
        // one-point lift never costs a pixel of hit area. Scaled by the eased warmth so
        // the button rises rather than jumping, and so it settles back down on leave.
        let paint_rect = rect.translate(Vec2::new(0.0, -warmth));
        let painter = ui.painter();

        match kind {
            ButtonKind::Primary => {
                draw_vertical_gradient_rounded_rect(
                    painter,
                    paint_rect,
                    BUTTON_RADIUS as f32,
                    BUTTON_PRIMARY_TOP,
                    BUTTON_PRIMARY_BOTTOM,
                );
                if warmth > 0.0 {
                    // `.btn.primary:hover{box-shadow:0 6px 22px rgba(246,130,31,.35)}`.
                    // egui's immediate-mode painter has no blurred-shadow primitive, so
                    // this is a soft double ring rather than a true blur — close enough
                    // to read as a glow at the sizes this button is drawn at.
                    //
                    // Both rings fade in with the hover rather than appearing at full
                    // strength: a glow that snaps on is the single most obviously
                    // un-CSS-like thing a ported button can do.
                    for (expand, alpha) in [(2.0, 0x40u8), (5.0, 0x18u8)] {
                        painter.rect_stroke(
                            paint_rect.expand(expand),
                            CornerRadius::same((BUTTON_RADIUS as f32 + expand) as u8),
                            Stroke::new(
                                2.0,
                                with_opacity(
                                    Color32::from_rgba_unmultiplied(0xF6, 0x82, 0x1F, alpha),
                                    warmth,
                                ),
                            ),
                            StrokeKind::Outside,
                        );
                    }
                }
            }
            ButtonKind::Secondary | ButtonKind::Compact => {
                // `.btn:hover{border-color:var(--accent)}`, interpolated rather than
                // switched: the border warms toward Blaze and cools back out.
                let border = lerp_colour(HAIRLINE, BLAZE, warmth);
                painter.rect(
                    paint_rect,
                    CornerRadius::same(BUTTON_RADIUS),
                    PANEL,
                    Stroke::new(1.0, border),
                    StrokeKind::Inside,
                );
            }
        }

        let text_colour = if kind == ButtonKind::Primary { BUTTON_PRIMARY_TEXT } else { TEXT };
        painter.text(paint_rect.center(), Align2::CENTER_CENTER, label, font, text_colour);
    }

    response
}

/// Tessellates a rounded rectangle into a triangle fan and colours every vertex by
/// its `y`, so the fill reads as one smooth top-to-bottom gradient rather than a
/// banded approximation.
///
/// Fan triangulation from the centroid is valid here because a rounded rect is
/// convex. Colouring every vertex — including the centroid — by the same
/// `y`-affine function is what makes the *interpolated* colour inside every
/// triangle equal that same function everywhere inside the shape: an affine
/// function commutes with the barycentric (convex) combination a rasteriser uses
/// to blend a triangle's vertex colours, so the result is an exact linear
/// gradient rather than an approximation of one, regardless of how the fan is cut.
fn draw_vertical_gradient_rounded_rect(
    painter: &egui::Painter,
    rect: Rect,
    radius: f32,
    top: Color32,
    bottom: Color32,
) {
    let colour_at_y = |y: f32| {
        let t = ((y - rect.top()) / rect.height().max(1.0)).clamp(0.0, 1.0);
        lerp_colour(top, bottom, t)
    };

    let boundary = rounded_rect_boundary(rect, radius, 8);
    let mut mesh = Mesh::default();
    let centre = rect.center();
    mesh.colored_vertex(centre, colour_at_y(centre.y));
    for p in &boundary {
        mesh.colored_vertex(*p, colour_at_y(p.y));
    }
    let n = boundary.len() as u32;
    for i in 0..n {
        let a = 1 + i;
        let b = 1 + (i + 1) % n;
        mesh.add_triangle(0, a, b);
    }
    painter.add(Shape::mesh(mesh));
}

/// The boundary of a rounded rectangle, walked clockwise (in screen coordinates,
/// where `y` grows downward) starting at the point where the left edge meets the
/// top-left arc. `segments_per_corner` points are emitted per ninety-degree arc.
fn rounded_rect_boundary(rect: Rect, radius: f32, segments_per_corner: usize) -> Vec<Pos2> {
    let r = radius.min(rect.width() / 2.0).min(rect.height() / 2.0).max(0.0);
    let pi = std::f32::consts::PI;
    // (arc centre, start angle, end angle), each pair tracing one corner's quarter
    // turn in the order the boundary is walked: top-left, top-right, bottom-right,
    // bottom-left. Angle 0 points along +x (right), increasing clockwise on screen.
    let corners = [
        (Pos2::new(rect.left() + r, rect.top() + r), pi, 1.5 * pi),
        (Pos2::new(rect.right() - r, rect.top() + r), 1.5 * pi, 2.0 * pi),
        (Pos2::new(rect.right() - r, rect.bottom() - r), 0.0, 0.5 * pi),
        (Pos2::new(rect.left() + r, rect.bottom() - r), 0.5 * pi, pi),
    ];
    let mut points = Vec::with_capacity(corners.len() * (segments_per_corner + 1));
    for (centre, start_angle, end_angle) in corners {
        for i in 0..=segments_per_corner {
            let t = i as f32 / segments_per_corner as f32;
            let angle = start_angle + (end_angle - start_angle) * t;
            points.push(Pos2::new(centre.x + r * angle.cos(), centre.y + r * angle.sin()));
        }
    }
    points
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::{Context, RawInput};

    fn drawn_shapes(kind: ButtonKind) -> (Vec<egui::Shape>, Response) {
        let ctx = Context::default();
        crate::theme::design_tokens::install(&ctx);
        let mut response = None;
        let mut out = ctx.run_ui(
            RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(400.0, 200.0))),
                ..Default::default()
            },
            |ui| {
                response = Some(draw_button(ui, "Watch the race", kind));
            },
        );
        out.textures_delta.clear();
        (out.shapes.into_iter().map(|c| c.shape).collect(), response.unwrap())
    }

    fn mesh_shapes(shapes: &[egui::Shape]) -> Vec<&egui::Mesh> {
        let mut out = Vec::new();
        fn walk<'a>(shapes: &'a [egui::Shape], out: &mut Vec<&'a egui::Mesh>) {
            for shape in shapes {
                match shape {
                    egui::Shape::Vec(children) => walk(children, out),
                    egui::Shape::Mesh(m) => out.push(m),
                    _ => {}
                }
            }
        }
        walk(shapes, &mut out);
        out
    }

    #[test]
    fn a_primary_button_paints_a_mesh_rather_than_a_flat_rect() {
        // The whole point of the tessellated fill: a solid RectShape approximation is
        // exactly the complaint ("the buttons all look weird") surviving the port.
        let (shapes, _) = drawn_shapes(ButtonKind::Primary);
        let meshes = mesh_shapes(&shapes);
        assert!(!meshes.is_empty(), "the primary button drew no mesh");
    }

    #[test]
    fn the_primary_buttons_mesh_gradient_runs_from_top_colour_to_bottom_colour() {
        let (shapes, _) = drawn_shapes(ButtonKind::Primary);
        let meshes = mesh_shapes(&shapes);
        let mesh = meshes.first().expect("a mesh was drawn");
        let top_vertex = mesh.vertices.iter().min_by(|a, b| a.pos.y.total_cmp(&b.pos.y)).unwrap();
        let bottom_vertex = mesh.vertices.iter().max_by(|a, b| a.pos.y.total_cmp(&b.pos.y)).unwrap();
        assert_eq!(top_vertex.color, BUTTON_PRIMARY_TOP, "the top of the gradient is not the top colour");
        assert_eq!(bottom_vertex.color, BUTTON_PRIMARY_BOTTOM, "the bottom of the gradient is not the bottom colour");
        assert_ne!(top_vertex.color, bottom_vertex.color, "a flat fill has no gradient at all");
    }

    #[test]
    fn a_secondary_button_draws_no_mesh_and_a_visible_border() {
        let (shapes, _) = drawn_shapes(ButtonKind::Secondary);
        assert!(mesh_shapes(&shapes).is_empty(), "a secondary button should not need a mesh");
        let has_stroke = shapes.iter().any(|s| matches!(s, egui::Shape::Rect(r) if r.stroke.width > 0.0));
        assert!(has_stroke, "the secondary button drew no border");
    }

    #[test]
    fn a_compact_button_is_smaller_than_a_secondary_one_for_the_same_label() {
        let (_, secondary) = drawn_shapes(ButtonKind::Secondary);
        let (_, compact) = drawn_shapes(ButtonKind::Compact);
        assert!(
            compact.rect.width() < secondary.rect.width(),
            "compact ({:.0}) is not narrower than secondary ({:.0})",
            compact.rect.width(),
            secondary.rect.width()
        );
        assert!(compact.rect.height() < secondary.rect.height());
    }

    #[test]
    fn the_rounded_rect_boundary_is_a_closed_convex_loop_inside_the_rect() {
        let rect = Rect::from_min_size(Pos2::new(10.0, 10.0), Vec2::new(120.0, 40.0));
        let points = rounded_rect_boundary(rect, 8.0, 8);
        assert_eq!(points.len(), 4 * 9);
        for p in &points {
            assert!(rect.expand(0.01).contains(*p), "boundary point {p:?} escaped {rect:?}");
        }
    }

    #[test]
    fn a_radius_larger_than_the_rect_is_clamped_rather_than_folding_the_shape() {
        // A pathologically small button (an empty label at Compact padding, say) must
        // never turn the fan self-intersecting.
        let rect = Rect::from_min_size(Pos2::ZERO, Vec2::new(6.0, 4.0));
        let points = rounded_rect_boundary(rect, 8.0, 8);
        for p in &points {
            assert!(rect.expand(0.01).contains(*p));
        }
    }
}
