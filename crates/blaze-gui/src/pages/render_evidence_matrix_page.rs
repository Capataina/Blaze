//! The evidence matrix: every architecture the classification sweep has measured, what
//! category it landed in, and how far the value of fusion spans across them.
//!
//! **The page's argument is the spread.** Fusing everything is worth +1525% on one
//! architecture and costs 29% on another, both measured on the same machine in the same
//! week. No fixed policy serves both ends of that, which is the whole case for measuring
//! a plan on the device rather than scoring it from a model. Everything else on the page
//! is there to stop that headline being over-read.
//!
//! **Three honesty obligations shape the layout, and each of them cost a design choice.**
//!
//! A category count that included provisional cells would read as a finished sweep. So a
//! provisional row is drawn hatched, badged, and excluded from every count, with the
//! provisional total printed beside the settled one rather than folded into it. The
//! campaign closed on 2026-08-24 with all three categories past their bar of three
//! distinct architectures, the intermediate column filled last (attention, the
//! mixture of experts, then the QK block once its polluted bands were traced to
//! machine contention). The full-fusion column's overflow to eight is the recorded
//! story rather than a defect in the page.
//!
//! The two instruments behind these rows are not interchangeable: a classification row
//! pays a full plan search and can take any verdict, while a width-sweep row is a
//! forced-plan screen that answers exactly one question, unfused versus the framework,
//! so it may testify in the no-fusion count and nowhere else. They share the spread,
//! because cutting the spread at the instrument boundary would hide the largest loss in
//! the project, and the caption says so.
//!
//! An architecture that flips category along a shape axis is the sharpest evidence here,
//! and it is invisible in any layout that files each architecture under one heading. The
//! flipper block draws both sides at once, linked, with the flip point marked.
//!
//! **No number on this page is written in this file.** Every figure comes from
//! `assets/classification_matrix.json`, which is a dated snapshot of the bench folder's
//! own classification table rather than a live view of it. The page says that in words,
//! because a snapshot presented as current is the same class of mistake as a provisional
//! cell presented as settled.

use crate::theme::design_tokens::{
    BLAZE, CARD_RADIUS, DIM, FLAME_1, FLAME_3, GLYPH_SEP, GROUND, HAIRLINE_BRIGHT, MUTED,
    PANEL2, STOCK_A, TEXT, body, card, display, display_medium, mono, mono_bold,
};
use crate::components::draw_badge::{BadgeTone, draw_badge};
use crate::charts::draw_diverging_bars::{self, BarScale, DivergingRow};
use crate::components::draw_letter_spaced_label::{draw_letter_spaced_label, em_spacing};
use crate::model::load_classification_matrix::{
    CategoryCount, ClassificationMatrix, Flipper, Instrument, MatrixRow, Verdict,
};
use egui::{Align, Color32, CornerRadius, Layout, Rect, Sense, Stroke, Ui, Vec2};

/// Matches the landing page's reading column, so the two pages feel like one document.
const CONTENT_MAX: f32 = 1120.0;
const COLUMN_GAP: f32 = 18.0;
const CARD_GAP: f32 = 13.0;

/// Below this content width the three category columns become one stacked column.
///
/// Measured rather than guessed: a category card needs about 250pt before its meaning
/// line stops wrapping into four lines, and three of those plus two gaps is 786pt. At
/// 1080pt with the rail expanded the content column is 764pt, which is under it.
const STACK_BELOW: f32 = 800.0;

/// The category's own colour, and it carries an argument.
///
/// Full fusion is drawn in the stock grey because the framework already agrees there:
/// Blaze wins nothing and charges a fee. Intermediate is Blaze orange, because it is the
/// only category no setting of the framework can reach. No fusion is the deep flame red,
/// because it is the case where the framework's own rule is actively wrong.
fn category_colour(verdict: Verdict) -> Color32 {
    match verdict {
        Verdict::Full => STOCK_A,
        Verdict::Intermediate => BLAZE,
        Verdict::None => FLAME_3,
        Verdict::Unclassifiable => DIM,
    }
}

pub fn render(ui: &mut Ui, matrix: &ClassificationMatrix) {
    let scroll_out = egui::ScrollArea::vertical()
        .auto_shrink([false, false])
        .id_salt("evidence-matrix-page")
        .show(ui, |ui| {
            let available = ui.available_width();
            let width = CONTENT_MAX.min(available - 12.0).max(320.0);
            let side_margin = ((available - width) * 0.5).max(6.0);

            ui.add_space(34.0);
            ui.horizontal_top(|ui| {
                ui.add_space(side_margin);
                ui.vertical(|ui| {
                    ui.set_width(width);
                    draw_header(ui, matrix, width);
                    ui.add_space(30.0);
                    draw_category_standing(ui, matrix, width);
                    ui.add_space(44.0);
                    draw_spread(ui, matrix, width);
                    ui.add_space(44.0);
                    draw_category_columns(ui, matrix, width);
                    ui.add_space(44.0);
                    draw_flippers(ui, matrix, width);
                    ui.add_space(44.0);
                    draw_batch_axis_null(ui, matrix, width);
                    ui.add_space(44.0);
                    draw_unresolved(ui, matrix, width);
                    ui.add_space(56.0);
                });
            });
        });
    crate::components::draw_scroll_edge_fades::fade_scroll_edges(ui, &scroll_out, crate::components::draw_scroll_edge_fades::PAGE_FADE);
}

// ── the header ───────────────────────────────────────────────────────────────────

fn draw_header(ui: &mut Ui, matrix: &ClassificationMatrix, width: f32) {
    draw_letter_spaced_label(
        ui,
        "THE EVIDENCE MATRIX",
        mono(11.5),
        BLAZE,
        em_spacing(11.5, 0.22),
    );
    ui.add_space(12.0);
    ui.label(
        egui::RichText::new("Every architecture measured, and the category it landed in")
            .font(display(28.0))
            .color(TEXT),
    );
    ui.add_space(12.0);
    let (widest_gain, widest_loss) = match matrix.spread_extremes() {
        Some(pair) => pair,
        None => return,
    };
    paragraph(
        ui,
        width,
        format!(
            "Fusing everything is worth {} on the {} and costs {} on the {}, on the same machine in the same week. \
             A single fixed policy cannot serve both ends of that span, which is the argument for measuring a plan \
             on the device instead of scoring it from a model.",
            signed(widest_gain.fusion_worth_pct.unwrap_or_default()),
            widest_gain.arch_label.to_lowercase(),
            signed(widest_loss.fusion_worth_pct.unwrap_or_default()),
            widest_loss.arch_label.to_lowercase(),
        ),
        body(15.0),
        MUTED,
    );
    ui.add_space(18.0);
    draw_provenance_strip(ui, matrix, width);
}

/// The provenance strip, which is also the staleness warning.
///
/// A snapshot drawn without its date reads as newer than it is, even now the campaign
/// behind it is closed. Hovering any chip gives the full sentence.
fn draw_provenance_strip(ui: &mut Ui, matrix: &ClassificationMatrix, width: f32) {
    let p = &matrix.provenance;
    card().show(ui, |ui| {
        let inner = width - 32.0;
        ui.set_width(inner);
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(8.0, 6.0);
            chip(ui, &p.kind.to_uppercase(), &p.staleness_note, BadgeTone::Blaze);
            chip(
                ui,
                &format!("bench @ {}", p.snapshot_commit),
                &format!("{}, read at repository head {}.", p.source, p.repo_head_at_snapshot),
                BadgeTone::Neutral,
            );
            chip(ui, &p.snapshot_taken, "The day the sweep behind these rows was run.", BadgeTone::Neutral);
            chip(ui, &p.machine, &p.contention_note, BadgeTone::Neutral);
            chip(
                ui,
                &format!("Burn {} @ {}", p.burn_version, p.burn_rev),
                &p.autotune,
                BadgeTone::Neutral,
            );
            chip(ui, "band", &p.band_definition, BadgeTone::Neutral);
            chip(ui, "fusion worth", &p.fusion_worth_definition, BadgeTone::Neutral);
            chip(ui, "two instruments", &p.instrument_note, BadgeTone::Neutral);
            chip(ui, "counting rule", &p.count_rule, BadgeTone::Neutral);
        });
    });
}

/// An in-place hover panel for painter-drawn rows, replacing the stock tooltip.
///
/// The stock tooltip anchored itself directly onto the row it describes, with a fill
/// one shade off the page, no border and a black-on-black shadow — so the row's own
/// bar vanished underneath an effectively invisible window and the reveal text read
/// as the row breaking rather than as a tooltip appearing (owner screenshot,
/// 2026-08-24). This draws on the tooltip layer, on an opaque GROUND panel with real
/// chrome, above the row it describes (below when the window edge is too close), so
/// the row itself always stays visible.
fn hover_provenance_panel(ui: &Ui, response: &egui::Response, text: &str) {
    if !response.hovered() {
        return;
    }
    let ctx = ui.ctx().clone();
    let painter = egui::Painter::new(
        ctx.clone(),
        egui::LayerId::new(egui::Order::Tooltip, response.id.with("provenance-panel")),
        ctx.viewport_rect(),
    );
    let galley = painter.layout(text.to_string(), body(12.5), TEXT, 380.0);
    let pad = Vec2::new(12.0, 9.0);
    let size = galley.size() + pad * 2.0;
    let row = response.rect;
    let screen = ctx.viewport_rect();
    let mut pos = egui::pos2(row.left(), row.top() - size.y - 8.0);
    if pos.y < screen.top() + 4.0 {
        pos.y = row.bottom() + 8.0;
    }
    pos.x = pos.x.clamp(screen.left() + 4.0, (screen.right() - size.x - 4.0).max(screen.left() + 4.0));
    let panel = Rect::from_min_size(pos, size);
    painter.rect(
        panel,
        CornerRadius::same(6),
        GROUND,
        Stroke::new(1.0, HAIRLINE_BRIGHT),
        egui::StrokeKind::Inside,
    );
    painter.galley(panel.min + pad, galley, TEXT);
}

fn chip(ui: &mut Ui, text: &str, hover: &str, tone: BadgeTone) {
    draw_badge(ui, text, tone).on_hover_text(
        egui::RichText::new(hover).font(body(12.5)).color(TEXT),
    );
}

// ── the category standing ────────────────────────────────────────────────────────

fn draw_category_standing(ui: &mut Ui, matrix: &ClassificationMatrix, width: f32) {
    let counts = matrix.counts();
    section_heading(
        ui,
        width,
        "WHERE THE SWEEP ENDED",
        "The campaign closed on 2026-08-24 with every category past its bar of three distinct architectures. \
         Architectures are counted once per category they settle in, so the two that flip category along a \
         shape axis are counted in both. A provisional cell is shown beside the count and never inside it.",
    );
    ui.add_space(16.0);

    if width < STACK_BELOW {
        for count in &counts {
            category_card(ui, width, count);
            ui.add_space(CARD_GAP);
        }
        return;
    }
    let card_width = (width - COLUMN_GAP * 2.0) / 3.0;
    ui.horizontal_top(|ui| {
        ui.spacing_mut().item_spacing.x = 0.0;
        for (index, count) in counts.iter().enumerate() {
            if index > 0 {
                ui.add_space(COLUMN_GAP);
            }
            column(ui, card_width, |ui| category_card(ui, card_width, count));
        }
    });
}

fn category_card(ui: &mut Ui, width: f32, count: &CategoryCount) {
    let colour = category_colour(count.verdict);
    card().show(ui, |ui| {
        let inner = width - 32.0;
        ui.set_width(inner);
        draw_letter_spaced_label(
            ui,
            count.verdict.title(),
            mono_bold(11.0),
            colour,
            em_spacing(11.0, 0.14),
        );
        ui.add_space(10.0);
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 5.0;
            ui.label(
                egui::RichText::new(format!("{}", count.settled.len()))
                    .font(display_medium(34.0))
                    .color(colour),
            );
            ui.label(
                egui::RichText::new(format!("/ {}", count.target))
                    .font(mono(13.0))
                    .color(DIM),
            );
        });
        ui.add_space(6.0);
        draw_meter(ui, inner, count, colour);
        ui.add_space(6.0);
        ui.label(
            egui::RichText::new(if count.met() {
                "bar met, campaign closed"
            } else {
                "closed short of the bar"
            })
            .font(mono(9.5))
            .color(if count.met() { colour } else { DIM }),
        );
        ui.add_space(10.0);
        wrapped(ui, inner, count.verdict.meaning(), body(12.5), MUTED);
        ui.add_space(8.0);
        let members = if count.settled.is_empty() {
            "no members yet".to_string()
        } else {
            count.settled.join(&format!(" {GLYPH_SEP} "))
        };
        wrapped(ui, inner, &members, mono(10.5), TEXT);
        // Always drawn, even when there is nothing provisional to report. Three cards
        // sitting in a row have to be the same height, and the first capture of this
        // page had the middle one hanging visibly lower than its neighbours purely
        // because it was the only category with a provisional cell to name.
        ui.add_space(6.0);
        let provisional = if count.provisional.is_empty() {
            "no provisional cells in this category".to_string()
        } else {
            format!(
                "+{} provisional, not counted: {}",
                count.provisional.len(),
                count.provisional.join(", ")
            )
        };
        wrapped(ui, inner, &provisional, mono(10.5), DIM);
    });
}

/// A segment meter: one filled cell per settled architecture, hollow cells to the
/// target, and a hatched cell per provisional member so the gap between what is
/// measured and what is claimed is visible rather than stated.
fn draw_meter(ui: &mut Ui, width: f32, count: &CategoryCount, colour: Color32) {
    let cells = count.target.max(count.settled.len()) + count.provisional.len();
    let gap = 3.0;
    let cell = ((width - gap * (cells.saturating_sub(1)) as f32) / cells as f32).max(2.0);
    let (response, painter) = ui.allocate_painter(Vec2::new(width, 9.0), Sense::hover());
    let top = response.rect.top();
    for index in 0..cells {
        let x = response.rect.left() + index as f32 * (cell + gap);
        let rect = Rect::from_min_size(egui::pos2(x, top), Vec2::new(cell, 9.0));
        let radius = CornerRadius::same(2);
        if index < count.settled.len() {
            painter.rect_filled(rect, radius, colour);
        } else if index < count.settled.len() + count.provisional.len() {
            painter.rect_filled(rect, radius, PANEL2);
            hatch(&painter, rect, colour.linear_multiply(0.5));
        } else {
            painter.rect_filled(rect, radius, PANEL2);
        }
    }
    hover_provenance_panel(
        ui,
        &response,
        &format!(
            "{} settled, {} provisional, against a target of {}.",
            count.settled.len(),
            count.provisional.len(),
            count.target
        ),
    );
}

// ── the spread ───────────────────────────────────────────────────────────────────

fn draw_spread(ui: &mut Ui, matrix: &ClassificationMatrix, width: f32) {
    let rows = matrix.spread_rows();
    section_heading(
        ui,
        width,
        "WHAT FUSION IS WORTH, ACROSS EVERYTHING MEASURED",
        "Right of the centre line, fusing everything pays. Left of it, refusing to fuse is faster. The scale is \
         signed logarithmic, because a fifteen hundred per cent gain and a four per cent loss cannot share a \
         linear axis and both stay visible.",
    );
    ui.add_space(14.0);
    card().show(ui, |ui| {
        let inner = width - 32.0;
        ui.set_width(inner);
        let bars: Vec<DivergingRow> = rows
            .iter()
            .map(|row| DivergingRow {
                label: row.short_label.clone(),
                percent: row.fusion_worth_pct.unwrap_or_default(),
                annotation: spread_annotation(row),
                emphasis: row.verdict == Verdict::Intermediate && !row.provisional,
                // COMPACT, single line. This used to be the full multi-line
                // provenance_text, and the reveal renders in-row on one line — the
                // two-line galley overflowed the 18pt row in both directions and
                // read as the row breaking (owner screenshot, 2026-08-24). The full
                // provenance stays one section down, on the per-cell cards.
                detail: spread_detail(row),
            })
            .collect();
        draw_diverging_bars::draw(ui, inner, &bars, BarScale::SignedLogarithmic);
        ui.add_space(12.0);
        // The two instruments named from the data rather than from prose here, because
        // the chart is the one place they sit on a shared axis and the reader needs to
        // know which of the two took a row before comparing any two bars.
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(8.0, 5.0);
            for instrument in &matrix.instruments {
                // One badge carrying both the tag and its expansion, rather than a badge
                // beside a label. The two-widget version overlapped: a badge drawn inside
                // a wrapped horizontal row does not reserve the width its own text needs,
                // so the label following it landed on top of "SEARCH".
                draw_badge(
                    ui,
                    &format!("{} {GLYPH_SEP} {}", instrument.short, instrument.label),
                    BadgeTone::Neutral,
                )
                .on_hover_text(
                    egui::RichText::new(&instrument.description)
                        .font(body(12.5))
                        .color(TEXT),
                );
            }
        });
        ui.add_space(10.0);
        wrapped(
            ui,
            inner,
            "A row marked SCREEN carries no verdict of its own. Screen rows share this chart because the \
             widest loss in the project is one of them, and a spread that stopped at the instrument boundary \
             would have hidden it. They are never mixed into a category count.",
            body(12.0),
            DIM,
        );
        ui.add_space(6.0);
        wrapped(
            ui,
            inner,
            "The batch-axis sweep is deliberately absent. Its largest cell reads +3733%, which would dominate \
             this scale, and it is a swept null about the batch axis rather than a classification of an \
             architecture.",
            body(12.0),
            DIM,
        );
    });
}

fn spread_annotation(row: &MatrixRow) -> String {
    let mut parts = vec![row.best_plan.clone()];
    if let Some(band) = row.band_pct {
        parts.push(format!("band {band:.2}%"));
    }
    for label in row.labels() {
        parts.push(label.to_string());
    }
    parts.join(&format!(" {GLYPH_SEP} "))
}

// ── the per-category cards ───────────────────────────────────────────────────────

fn draw_category_columns(ui: &mut Ui, matrix: &ClassificationMatrix, width: f32) {
    section_heading(
        ui,
        width,
        "EVERY CELL, FILED UNDER ITS VERDICT",
        "One card per measured cell, from the full plan search only. Hover any card for its full provenance: \
         the plan that won, the margin, the band it was measured against, and what the row is doing here.",
    );
    ui.add_space(16.0);

    if width < STACK_BELOW {
        for verdict in Verdict::CATEGORIES {
            category_column(ui, matrix, width, verdict);
            ui.add_space(24.0);
        }
        return;
    }
    let column_width = (width - COLUMN_GAP * 2.0) / 3.0;
    ui.horizontal_top(|ui| {
        ui.spacing_mut().item_spacing.x = 0.0;
        for (index, verdict) in Verdict::CATEGORIES.iter().enumerate() {
            if index > 0 {
                ui.add_space(COLUMN_GAP);
            }
            column(ui, column_width, |ui| {
                category_column(ui, matrix, column_width, *verdict)
            });
        }
    });
}

fn category_column(ui: &mut Ui, matrix: &ClassificationMatrix, width: f32, verdict: Verdict) {
    let colour = category_colour(verdict);
    draw_letter_spaced_label(
        ui,
        verdict.title(),
        mono_bold(11.0),
        colour,
        em_spacing(11.0, 0.14),
    );
    ui.add_space(10.0);
    for row in matrix.rows_in(verdict) {
        cell_card(ui, width, row, colour);
        ui.add_space(CARD_GAP);
    }
}

/// One measured cell. A provisional cell is hatched so it reads as unfinished at a
/// glance rather than only on reading its badge.
fn cell_card(ui: &mut Ui, width: f32, row: &MatrixRow, colour: Color32) {
    let response = card().show(ui, |ui| {
        let inner = width - 32.0;
        ui.set_width(inner);
        ui.label(
            egui::RichText::new(&row.arch_label)
                .font(display_medium(14.0))
                .color(TEXT),
        );
        ui.add_space(3.0);
        wrapped(ui, inner, &row.shape, mono(10.0), DIM);
        ui.add_space(8.0);
        ui.horizontal(|ui| {
            // Restated rather than inherited. The column this card sits in zeroes
            // item_spacing.x so its own three columns can be placed by arithmetic, and
            // egui passes that down: the first capture of this page read
            // "+1526%fusion worth" with the figure and its caption touching.
            ui.spacing_mut().item_spacing.x = 6.0;
            let figure = match row.margin_pct {
                Some(margin) => signed(margin),
                None => match row.fusion_worth_pct {
                    Some(worth) => signed(worth),
                    None => "no figure".to_string(),
                },
            };
            ui.label(
                egui::RichText::new(figure)
                    .font(mono_bold(17.0))
                    .color(colour),
            );
            let caption = if row.margin_pct.is_some() {
                "vs the framework's pick"
            } else {
                "fusion worth"
            };
            ui.label(egui::RichText::new(caption).font(body(10.5)).color(DIM));
        });
        ui.add_space(6.0);
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(6.0, 4.0);
            let tone = if row.provisional {
                BadgeTone::Neutral
            } else {
                BadgeTone::Blaze
            };
            draw_badge(ui, &row.best_plan, tone);
            if let Some(label) = &row.snr_label {
                draw_badge(ui, label, BadgeTone::Neutral);
            }
            for label in row.labels() {
                draw_badge(ui, label, BadgeTone::Neutral);
            }
        });
    });
    let rect = response.response.rect;
    if row.provisional {
        hatch(ui.painter(), rect, HAIRLINE_BRIGHT);
    }
    hover_provenance_panel(ui, &response.response, &provenance_text(row));
}

/// The spread row's hover reveal: the key figures on ONE line, because the reveal
/// draws inside an 18pt row. The full story is [`provenance_text`], on the cards.
fn spread_detail(row: &MatrixRow) -> String {
    let mut parts = Vec::new();
    if let Some(worth) = row.fusion_worth_pct {
        parts.push(format!("worth {}", signed(worth)));
    }
    if let Some(margin) = row.margin_pct {
        parts.push(format!("margin {}", signed(margin)));
    }
    match (row.band_pct, &row.snr_label) {
        (Some(band), Some(snr)) => parts.push(format!("band {band:.2}% at {snr}")),
        (Some(band), None) => parts.push(format!("band {band:.2}%")),
        _ => {}
    }
    parts.join(&format!(" {GLYPH_SEP} "))
}

/// Everything the reader would otherwise have to open the bench folder to learn.
fn provenance_text(row: &MatrixRow) -> String {
    let mut lines = vec![format!("{} at {}", row.arch_label, row.shape)];
    lines.push(format!("Instrument: {}", match row.instrument() {
        Instrument::Search => "full plan search, three interleaved rounds",
        Instrument::Screen => "forced-plan screen, no selection and no verdict",
    }));
    lines.push(format!("Best plan: {}", row.best_plan));
    if let Some(worth) = row.fusion_worth_pct {
        lines.push(format!("Fusion worth: {}", signed(worth)));
    }
    if let Some(margin) = row.margin_pct {
        lines.push(format!("Margin against the framework's pick: {}", signed(margin)));
    }
    match (row.band_pct, &row.snr_label) {
        (Some(band), Some(snr)) => lines.push(format!("Band {band:.2}% at {snr}")),
        (Some(band), None) => lines.push(format!("Band {band:.2}%")),
        _ => lines.push("No band recorded for this cell.".to_string()),
    }
    if let Some(snr) = row.snr {
        // Three times the band is this project's own bar for a resolved result, taken
        // from the standard error gate the runtime planner decides on.
        lines.push(if snr >= 3.0 {
            format!("Resolved: {snr:.1} times the band, past the project's 3x bar.")
        } else {
            format!("Not resolved: {snr:.1} times the band, under the project's 3x bar.")
        });
    }
    if !row.repeat_worth_pct.is_empty() {
        let runs: Vec<String> = row
            .repeat_worth_pct
            .iter()
            .zip(row.repeat_band_pct.iter().chain(std::iter::repeat(&f64::NAN)))
            .map(|(worth, band)| {
                if band.is_nan() {
                    signed(*worth)
                } else {
                    format!("{} at {band:.2}%", signed(*worth))
                }
            })
            .collect();
        lines.push(format!("{} runs: {}", runs.len(), runs.join(", ")));
    }
    if !row.labels().is_empty() {
        lines.push(row.labels().join(&format!(" {GLYPH_SEP} ")));
    }
    lines.push(String::new());
    lines.push(row.note.clone());
    lines.join("\n")
}

// ── the flippers ─────────────────────────────────────────────────────────────────

fn draw_flippers(ui: &mut Ui, matrix: &ClassificationMatrix, width: f32) {
    section_heading(
        ui,
        width,
        "THE TWO THAT CHANGE CATEGORY",
        "Two architectures are members of two categories at once, and one number in their shape is the whole \
         difference. This is the sharpest form of the argument: not that a fixed policy is wrong on average, \
         but that it is wrong and right on the same graph one width apart.",
    );
    ui.add_space(16.0);
    for (index, flipper) in matrix.flippers.iter().enumerate() {
        if index > 0 {
            ui.add_space(CARD_GAP);
        }
        flipper_card(ui, matrix, width, flipper);
    }
}

fn flipper_card(ui: &mut Ui, matrix: &ClassificationMatrix, width: f32, flipper: &Flipper) {
    card().show(ui, |ui| {
        let inner = width - 32.0;
        ui.set_width(inner);
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 8.0;
            ui.label(
                egui::RichText::new(&flipper.label)
                    .font(display_medium(16.0))
                    .color(TEXT),
            );
            let tone = if flipper.claim == "well supported" {
                BadgeTone::Blaze
            } else {
                BadgeTone::Neutral
            };
            draw_badge(ui, &flipper.claim.to_uppercase(), tone).on_hover_text(
                egui::RichText::new(&flipper.mechanism)
                    .font(body(12.5))
                    .color(TEXT),
            );
            ui.label(
                egui::RichText::new(format!("flips on {}", flipper.axis))
                    .font(mono(10.5))
                    .color(DIM),
            );
        });
        ui.add_space(12.0);
        draw_flip_axis(ui, inner, flipper);
        ui.add_space(12.0);
        wrapped(ui, inner, &flipper.mechanism, body(12.5), MUTED);
        ui.add_space(10.0);
        let rows = matrix.flipper_rows(&flipper.architecture, Instrument::Screen);
        if !rows.is_empty() {
            wrapped(
                ui,
                inner,
                "Measured on the forced-plan screen, which is why these cells carry no verdict of their own. \
                 The full plan search agrees with them at the two widths it also covered.",
                body(11.5),
                DIM,
            );
        }
    });
}

/// The flip drawn as one axis: aligned shapes on the left in the full-fusion colour,
/// unaligned on the right in the no-fusion colour, with the flip point between them.
///
/// Two columns rather than two lists, because the claim is about the *boundary*: the
/// reader should see that 1024 and 1025 are adjacent and that the category changes
/// between them.
fn draw_flip_axis(ui: &mut Ui, width: f32, flipper: &Flipper) {
    let height = 58.0;
    let (response, painter) = ui.allocate_painter(Vec2::new(width, height), Sense::hover());
    let rect = response.rect;
    let mid = rect.center().x;
    let baseline = rect.top() + 34.0;

    // The two halves, each a soft plate so the boundary reads as a boundary.
    let left_plate = Rect::from_min_max(rect.left_top(), egui::pos2(mid - 8.0, rect.bottom()));
    let right_plate = Rect::from_min_max(egui::pos2(mid + 8.0, rect.top()), rect.right_bottom());
    painter.rect_filled(left_plate, CornerRadius::same(CARD_RADIUS), PANEL2);
    painter.rect_filled(right_plate, CornerRadius::same(CARD_RADIUS), PANEL2);

    painter.text(
        egui::pos2(left_plate.left() + 12.0, rect.top() + 12.0),
        egui::Align2::LEFT_CENTER,
        "FULL FUSION",
        mono_bold(9.5),
        category_colour(Verdict::Full),
    );
    painter.text(
        egui::pos2(right_plate.right() - 12.0, rect.top() + 12.0),
        egui::Align2::RIGHT_CENTER,
        "NO FUSION",
        mono_bold(9.5),
        category_colour(Verdict::None),
    );

    // Both runs march AWAY from the seam, so the two shapes the category flips between
    // end up adjacent across the dashed line. Anchored at the outer edges instead, the
    // first drawing of this put 1024 and 1025 at opposite ends of the card, which is
    // the visual opposite of the claim that one number is the whole difference.
    chips_along(
        &painter,
        left_plate.right() - 12.0,
        baseline,
        &flipper.full_shapes,
        &flipper.axis_short,
        category_colour(Verdict::Full),
        true,
    );
    chips_along(
        &painter,
        right_plate.left() + 12.0,
        baseline,
        &flipper.none_shapes,
        &flipper.axis_short,
        category_colour(Verdict::None),
        false,
    );

    // The flip point itself: a dashed seam between the two adjacent shapes.
    let mut y = rect.top() + 8.0;
    while y < rect.bottom() - 4.0 {
        painter.line_segment(
            [egui::pos2(mid, y), egui::pos2(mid, y + 4.0)],
            Stroke::new(1.0, HAIRLINE_BRIGHT),
        );
        y += 8.0;
    }
    painter.text(
        egui::pos2(mid, rect.bottom() - 8.0),
        egui::Align2::CENTER_CENTER,
        format!(
            "{} {} to {}",
            flipper.axis_short, flipper.flip_between[0], flipper.flip_between[1]
        ),
        mono(9.5),
        FLAME_1,
    );

    hover_provenance_panel(
        ui,
        &response,
        &format!(
            "{} wants fusion at {} and does not at {}. The flip happens between {} and {}.",
            flipper.label,
            flipper.full_shapes.join(", "),
            flipper.none_shapes.join(", "),
            flipper.flip_between[0],
            flipper.flip_between[1],
        ),
    );
}

fn chips_along(
    painter: &egui::Painter,
    anchor_x: f32,
    y: f32,
    shapes: &[String],
    axis_short: &str,
    colour: Color32,
    right_to_left: bool,
) {
    let chip_gap = 6.0;
    let mut x = anchor_x;
    for shape in shapes {
        let text = format!("{axis_short}{shape}");
        let galley = painter.layout_no_wrap(text, mono(10.5), colour);
        let size = Vec2::new(galley.size().x + 14.0, 18.0);
        let rect = if right_to_left {
            Rect::from_min_size(egui::pos2(x - size.x, y - size.y * 0.5), size)
        } else {
            Rect::from_min_size(egui::pos2(x, y - size.y * 0.5), size)
        };
        painter.rect_filled(rect, CornerRadius::same(3), Color32::TRANSPARENT);
        painter.rect_stroke(
            rect,
            CornerRadius::same(3),
            Stroke::new(1.0, colour.linear_multiply(0.6)),
            egui::StrokeKind::Inside,
        );
        painter.galley(
            egui::pos2(rect.center().x - galley.size().x * 0.5, rect.center().y - galley.size().y * 0.5),
            galley,
            colour,
        );
        if right_to_left {
            x -= size.x + chip_gap;
        } else {
            x += size.x + chip_gap;
        }
    }
}

// ── the batch axis, which is a null ──────────────────────────────────────────────

/// The batch sweep, which found nothing, drawn because what it found nothing *of* is
/// the interesting part.
///
/// These rows are kept off the category cards and off the spread: they are a sweep of
/// one axis rather than a classification of an architecture, and their largest cell
/// would dominate any scale it shared. Here they are a ladder, which is the shape the
/// finding actually has.
fn draw_batch_axis_null(ui: &mut Ui, matrix: &ClassificationMatrix, width: f32) {
    let rows = matrix.batch_axis_rows();
    if rows.is_empty() {
        return;
    }
    section_heading(
        ui,
        width,
        "THE AXIS THAT CHANGED NOTHING",
        "Two architectures were swept across a factor of eight in batch size, looking for a category flip. \
         Neither flipped. The direction is what makes the null worth drawing: fusion gets steadily more \
         valuable as these tensors grow, which is the opposite of what an external report predicts on a \
         different backend.",
    );
    ui.add_space(14.0);
    card().show(ui, |ui| {
        let inner = width - 32.0;
        ui.set_width(inner);
        let widest = rows
            .iter()
            .filter_map(|r| r.fusion_worth_pct)
            .fold(1.0f64, f64::max);
        let mut previous = String::new();
        for row in &rows {
            if row.architecture != previous {
                if !previous.is_empty() {
                    ui.add_space(10.0);
                }
                previous = row.architecture.clone();
                ui.label(
                    egui::RichText::new(&row.arch_label)
                        .font(mono_bold(10.0))
                        .color(MUTED),
                );
                ui.add_space(4.0);
            }
            batch_rung(ui, inner, row, widest);
        }
        ui.add_space(12.0);
        wrapped(
            ui,
            inner,
            "Both arms move the same way, which is what tells a null apart from a property of one \
             architecture. The reading is that the batch axis is not where a verdict flip lives on this \
             backend, and that the mechanism the external report names either does not apply here or does \
             not bite below the shapes one machine can reach.",
            body(12.0),
            DIM,
        );
    });
}

/// One rung of the ladder: the shape, a bar on a shared logarithmic scale, and the
/// figure. Logarithmic because these rows span +6% to +3733% and a linear bar would
/// render the first four as nothing at all.
fn batch_rung(ui: &mut Ui, width: f32, row: &MatrixRow, widest: f64) {
    let worth = row.fusion_worth_pct.unwrap_or_default();
    let label_width = 132.0;
    let figure_width = 96.0;
    let track = (width - label_width - figure_width - 16.0).max(40.0);
    let (response, painter) = ui.allocate_painter(Vec2::new(width, 18.0), Sense::hover());
    let rect = response.rect;
    painter.text(
        egui::pos2(rect.left(), rect.center().y),
        egui::Align2::LEFT_CENTER,
        &row.short_label,
        mono(10.0),
        MUTED,
    );
    let track_left = rect.left() + label_width;
    let full = Rect::from_min_size(
        egui::pos2(track_left, rect.center().y - 5.0),
        Vec2::new(track, 10.0),
    );
    painter.rect_filled(full, CornerRadius::same(3), PANEL2);
    let fraction = ((1.0 + worth.max(0.0)).ln() / (1.0 + widest).ln()).clamp(0.0, 1.0) as f32;
    painter.rect_filled(
        Rect::from_min_size(full.min, Vec2::new(full.width() * fraction, 10.0)),
        CornerRadius::same(3),
        category_colour(Verdict::Full),
    );
    painter.text(
        egui::pos2(rect.right(), rect.center().y),
        egui::Align2::RIGHT_CENTER,
        signed(worth),
        mono(10.5),
        TEXT,
    );
    hover_provenance_panel(ui, &response, &provenance_text(row));
}

// ── the unresolved ───────────────────────────────────────────────────────────────

fn draw_unresolved(ui: &mut Ui, matrix: &ClassificationMatrix, width: f32) {
    let rows = matrix.unresolved();
    if rows.is_empty() {
        return;
    }
    section_heading(
        ui,
        width,
        "WHAT RESOLVED NOTHING",
        "These shapes were measured and produced no usable verdict, because fusion's own worth sat inside the \
         noise band. They are kept here rather than dropped: a table showing only the shapes that classified \
         would read as a cleaner sweep than the one that actually ran.",
    );
    ui.add_space(14.0);
    card().show(ui, |ui| {
        let inner = width - 32.0;
        ui.set_width(inner);
        for (index, row) in rows.iter().enumerate() {
            if index > 0 {
                ui.add_space(10.0);
            }
            let response = ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = Vec2::new(8.0, 4.0);
                ui.label(
                    egui::RichText::new(&row.arch_label)
                        .font(display_medium(13.0))
                        .color(TEXT),
                );
                ui.label(egui::RichText::new(&row.shape).font(mono(10.0)).color(DIM));
                if let Some(band) = row.band_pct {
                    draw_badge(ui, &format!("band {band:.2}%"), BadgeTone::Neutral);
                }
                if let Some(snr) = &row.snr_label {
                    draw_badge(ui, snr, BadgeTone::Neutral);
                }
            });
            hover_provenance_panel(ui, &response.response, &provenance_text(row));
            ui.add_space(4.0);
            wrapped(ui, inner, &row.note, body(12.0), MUTED);
        }
    });
}

// ── shared drawing ───────────────────────────────────────────────────────────────

fn section_heading(ui: &mut Ui, width: f32, kicker: &str, lede: &str) {
    draw_letter_spaced_label(ui, kicker, mono(11.0), BLAZE, em_spacing(11.0, 0.22));
    ui.add_space(10.0);
    paragraph(ui, width.min(820.0), lede, body(13.5), MUTED);
}

fn column(ui: &mut Ui, width: f32, contents: impl FnOnce(&mut Ui)) {
    ui.allocate_ui_with_layout(
        Vec2::new(width, 0.0),
        Layout::top_down(Align::LEFT),
        |ui: &mut Ui| {
            ui.set_width(width);
            contents(ui);
        },
    );
}

fn paragraph(ui: &mut Ui, width: f32, text: impl Into<String>, font: egui::FontId, colour: Color32) {
    column(ui, width, |ui| {
        ui.add(egui::Label::new(egui::RichText::new(text.into()).font(font).color(colour)).wrap());
    });
}

fn wrapped(ui: &mut Ui, width: f32, text: &str, font: egui::FontId, colour: Color32) {
    paragraph(ui, width, text, font, colour);
}

/// Diagonal hatching, which is how a provisional cell says it is unfinished without
/// needing to be read.
fn hatch(painter: &egui::Painter, rect: Rect, colour: Color32) {
    let spacing = 7.0;
    let stroke = Stroke::new(1.0, colour);
    let mut offset = -rect.height();
    while offset < rect.width() {
        let a = egui::pos2(rect.left() + offset, rect.bottom());
        let b = egui::pos2(rect.left() + offset + rect.height(), rect.top());
        let clipped = painter.with_clip_rect(rect);
        clipped.line_segment([a, b], stroke);
        offset += spacing;
    }
}

/// A signed percentage, now genuinely matching the rest of the app.
///
/// This was a local implementation whose doc comment claimed to match the landing page
/// and did not: it printed two decimals at every magnitude under 100 where the landing
/// page collapsed whole numbers and printed one, so `-28.88` rendered `-28.88%` here
/// and `-28.9%` three pages away. It is an alias for the shared formatter, kept as a
/// name because `signed(worth)` reads better than the fully-qualified call at the ten
/// sites in this file that use it.
fn signed(value: f64) -> String {
    crate::model::format_measurements::signed_percent(value)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Re-pinned when this page stopped carrying its own percentage formatter**, and
    /// two of these four moved. They are re-pinned to the shared policy's answers
    /// rather than the assertion being loosened, because the old answers were the
    /// divergence this page's formatter existed as: its doc comment claimed to match
    /// the landing page while printing two decimals where the landing page printed one.
    ///
    /// What changed, and why each is now right:
    ///
    /// ```text
    ///   -28.88  "-28.88%" -> "-28.9%"   three significant figures at this
    ///                                   magnitude; the second decimal was noise
    ///     0.0   "+0.00%"  -> "+0%"      trailing zeros carry no information
    /// ```
    ///
    /// The two that did not move are the ones that were already agreeing with the rest
    /// of the app by coincidence.
    #[test]
    fn a_signed_percentage_carries_its_sign_and_drops_a_pointless_decimal() {
        assert_eq!(signed(4.22), "+4.22%");
        assert_eq!(signed(-28.88), "-28.9%");
        assert_eq!(signed(1525.69), "+1526%");
        assert_eq!(signed(0.0), "+0%");
    }

    /// Every category has a colour, and the three real ones are visibly different.
    #[test]
    fn each_category_is_drawn_in_its_own_colour() {
        let colours: Vec<Color32> = Verdict::CATEGORIES.iter().map(|v| category_colour(*v)).collect();
        assert_eq!(colours.len(), 3);
        assert_ne!(colours[0], colours[1]);
        assert_ne!(colours[1], colours[2]);
        assert_ne!(colours[0], colours[2]);
    }

    /// The hover text is the page's whole provenance obligation, so it has to carry
    /// the instrument, the band and the note rather than only the headline figure.
    #[test]
    fn the_hover_provenance_names_the_instrument_the_band_and_the_note() {
        let matrix = ClassificationMatrix::load_embedded();
        for row in &matrix.rows {
            let text = provenance_text(row);
            assert!(text.contains(&row.arch_label), "{} lost its label", row.shape);
            assert!(text.contains("Instrument:"), "{} lost its instrument", row.shape);
            assert!(text.contains(&row.note), "{} lost its note", row.shape);
            if let Some(band) = row.band_pct {
                assert!(
                    text.contains(&format!("{band:.2}")),
                    "{} lost its band",
                    row.shape
                );
            } else {
                assert!(text.contains("No band recorded"));
            }
        }
    }

    /// The six repeat runs behind the provisional MLP cell are the reason it is
    /// provisional, so they have to be reachable rather than averaged away silently.
    #[test]
    fn a_repeated_cell_shows_every_run_it_rests_on() {
        let matrix = ClassificationMatrix::load_embedded();
        let repeated = matrix
            .rows
            .iter()
            .find(|r| !r.repeat_worth_pct.is_empty())
            .expect("the snapshot carries a repeated cell");
        let text = provenance_text(repeated);
        assert!(text.contains("6 runs:"));
        for run in &repeated.repeat_worth_pct {
            assert!(text.contains(&signed(*run)), "run {run} is missing");
        }
    }

    /// A provisional cell must never be drawn as though it settled.
    #[test]
    fn every_provisional_row_carries_the_provisional_label() {
        let matrix = ClassificationMatrix::load_embedded();
        for row in matrix.rows.iter().filter(|r| r.provisional) {
            assert!(
                row.labels().contains(&"PROVISIONAL"),
                "{} at {} is provisional and unlabelled",
                row.architecture,
                row.shape
            );
        }
    }

    /// The spread's annotations are the only place a screen row admits what it is.
    #[test]
    fn a_screen_row_says_so_in_its_annotation() {
        let matrix = ClassificationMatrix::load_embedded();
        for row in matrix.spread_rows() {
            let annotation = spread_annotation(row);
            if row.instrument() == Instrument::Screen {
                assert!(
                    annotation.contains("SCREEN"),
                    "{} at {} hides its instrument",
                    row.architecture,
                    row.shape
                );
            }
        }
    }
}
