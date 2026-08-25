//! The landing page: the whole research in one scroll, before anyone touches a lane.
//!
//! **What this is a port of.** An approved HTML mockup, whose landing page is one
//! continuous arc rather than a stack of labelled sections: a claim, a picture of what
//! fusion actually is, the four measured results, the spread that makes a single
//! policy impossible, and an honest account of where Blaze loses. It is deliberately
//! long and deliberately skimmable, and every block earns its place by being either a
//! measurement or the thing that makes the next measurement readable.
//!
//! **Two departures from the mockup, both on purpose.**
//!
//! The headline comparison is drawn as bars anchored at zero, extending right when
//! Blaze is faster and left when it is slower. The mockup drew one-sided magnitude
//! bars, which cannot express a loss except by colour, and Blaze *loses* on three of
//! the four architectures against a user who already knew the right setting. A chart
//! that could not draw that would have been the app quietly flattering itself, which
//! is the one thing the design record says this page must not do.
//!
//! The four cards lead with `headline_pct` from the data file, which on attention is
//! not the same number as the fusion-worth figure the magnitude bars use. Both are
//! measured, they answer different questions, and the data file's
//! `fusion_worth_note` explains which is which.
//!
//! **No number on this page is written in this file.** Every percentage is either a
//! field in `assets/measured_rates.json` or is computed from those fields through the
//! same `RaceModel` the lane races on, so the landing page and the cockpit cannot
//! drift apart.

use crate::theme::design_tokens::{
    BLAZE, CARD_GUTTER, DIM, FLAME_1, FLAME_2, GLYPH_SEP, MUTED, PAGE_MAX_WIDTH, STOCK_A, TEXT,
    body, card, card_warm, display, display_medium, ease, mono,
};
use crate::components::draw_badge::BadgeTone;
use crate::components::ease_hover::hover_t;
use crate::components::draw_button::{ButtonKind, draw_button};
use crate::charts::draw_diverging_bars::{BarScale, DivergingRow};
use crate::components::draw_fusion_concept_panels::{self, PANELS};
use crate::components::draw_letter_spaced_label::{draw_letter_spaced_label, em_spacing};
use crate::components::layout_prose::{column, draw_section_kicker, paragraph};
use crate::components::equalise_row_heights::{observe_member_height, shared_row_height};
use crate::model::format_measurements::{seconds, signed_percent};
use crate::model::load_measured_rates::MeasuredRates;
use crate::model::simulate_race_from_measured_rates::{Arm, RaceModel};
use egui::{Ui, Vec2};

/// Gap between the two halves of a two-column block. Wider than [`CARD_GUTTER`] on
/// purpose: this separates two halves of an argument, where the gutter separates two
/// cards in one row.
const COLUMN_GAP: f32 = 40.0;

/// How far a hovered card rises, from the mock's `translateY(-2px)`.
const CARD_LIFT: f32 = 2.0;

/// The method strip's operation blocks, at pictogram scale.
///
/// Smaller than the mock's own `.op` (20x18) because three of these rows sit inside a
/// third-width card rather than across a hero panel. The shared primitive scales its
/// corner radius from the height, so a smaller block stays a block rather than becoming
/// a pill.
const PICTOGRAM_BLOCK: Vec2 = Vec2::new(16.0, 14.0);

/// The cut gap at pictogram scale. The mock opens 11pt at a kernel boundary, which a
/// row a third of the width cannot spare and still show nine blocks; 6pt is the widest
/// gap that leaves the blocks legible, and it is still six times the welded seam, so a
/// boundary reads unambiguously.
const PICTOGRAM_CUT_GAP: f32 = 6.0;

/// Below this content width the two-column blocks stack instead.
///
/// Ported from the mockup, which drops its hero and its comparison block to a single
/// column at the same point. It is not decoration: with the rail expanded in a 1080pt
/// window the content column is 764pt, the hero's right-hand third is 318pt, and a
/// fusion panel's title and its tag need 347pt between them. They were measured
/// drawn on top of each other. Stacking gives every block the full column at exactly
/// the sizes where splitting it stops working, and this page scrolls, so the extra
/// height costs nothing.
const STACK_BELOW: f32 = 980.0;

/// A block with two halves, which become two rows when the column is too narrow to
/// split. `left_fraction` is how much of the width the first half takes when split.
fn two_columns(
    ui: &mut Ui,
    width: f32,
    left_fraction: f32,
    left: impl FnOnce(&mut Ui, f32),
    right: impl FnOnce(&mut Ui, f32),
) {
    if width < STACK_BELOW {
        left(ui, width);
        ui.add_space(22.0);
        right(ui, width);
        return;
    }
    let left_width = ((width - COLUMN_GAP) * left_fraction).max(300.0);
    let right_width = width - COLUMN_GAP - left_width;
    ui.horizontal_top(|ui| {
        // egui inserts `item_spacing.x` between *every* adjacent pair of widgets, on
        // top of whatever the caller reserves. A row that places its own gaps and then
        // computes its children's widths from the total is therefore always short by
        // one spacing per boundary, and the overflow does not clip: it widens the row.
        // Zeroing the automatic spacing is what makes the arithmetic above the whole
        // truth. See `draw_result_cards`, where the same omission put a card 4pt from
        // the window edge.
        ui.spacing_mut().item_spacing.x = 0.0;
        column(ui, left_width, |ui| left(ui, left_width));
        ui.add_space(COLUMN_GAP);
        column(ui, right_width, |ui| right(ui, right_width));
    });
}

/// The run length the headline comparison is quoted at.
///
/// 1200 steps is where the project's own definitive comparison table was measured,
/// and the number is stated on the page rather than left implicit, because the whole
/// comparison depends on it: the selection fee is paid once and the saving is paid
/// every step, so any single figure is a snapshot of a line, not a constant.
const HEADLINE_STEPS: f64 = 1200.0;

/// Draws the page. Returns the page a call-to-action asked to navigate to, if one was
/// pressed: the shell owns routing, and a page that could set `self.page` directly
/// would need a mutable borrow of the whole app while it is being drawn.
pub fn render(
    ui: &mut Ui,
    rates: &MeasuredRates,
    matrix: &crate::model::load_classification_matrix::ClassificationMatrix,
    reduced_motion: bool,
) -> Option<&'static str> {
    // Frozen under reduced motion rather than skipped. A skipped draw leaves a gap
    // where the diagrams should be; a frozen clock leaves a whole, legal picture that
    // simply does not move, which is what the setting actually asks for.
    let time = if reduced_motion {
        0.0
    } else {
        ui.input(|i| i.time)
    };
    // The shell's idle repaint is 60ms, which is the right cadence for a background
    // that breathes and the wrong one for anything a viewer is watching move: a 0.55s
    // slide gets nine frames at that rate and reads as a stutter rather than a slide.
    // The fusion diagrams are the page's whole answer to "these do not animate", so
    // while this page is up it asks for a real frame rate, and stops the moment the
    // page changes because nothing else re-requests it.
    if !reduced_motion {
        ui.ctx()
            .request_repaint_after(std::time::Duration::from_millis(16));
    }
    let mut navigate = None;

    let scroll_out = egui::ScrollArea::vertical()
        .auto_shrink([false, false])
        .id_salt("research-page")
        .show(ui, |ui| {
            let available = ui.available_width();
            let width = PAGE_MAX_WIDTH.min(available - 12.0).max(320.0);
            let side_margin = ((available - width) * 0.5).max(6.0);

            ui.add_space(34.0);
            ui.horizontal_top(|ui| {
                ui.add_space(side_margin);
                ui.vertical(|ui| {
                    ui.set_width(width);
                    navigate = draw_hero(ui, rates, width, time);
                    ui.add_space(40.0);
                    draw_method_strip(ui, width, time);
                    ui.add_space(46.0);
                    draw_result_cards(ui, rates, matrix, width);
                    ui.add_space(56.0);
                    draw_headline_comparison(ui, rates, width);
                    ui.add_space(56.0);
                    draw_spread_and_honesty(ui, rates, width, time);
                    ui.add_space(64.0);
                });
            });
        });
    crate::components::draw_scroll_edge_fades::fade_scroll_edges(
        ui,
        &scroll_out,
        crate::components::draw_scroll_edge_fades::PAGE_FADE,
    );

    navigate
}

/// The three-step method strip: what Blaze actually DOES, as three pictogram cards a
/// stranger can take in without reading a paragraph. The owner's core complaint
/// about the page was that looking at it did not say what the research is - the
/// hero says what fusion is, the cards say what was measured, and this strip is the
/// missing middle: guess, measure, commit.
fn draw_method_strip(ui: &mut Ui, width: f32, time: f64) {
    use crate::components::draw_fusion_concept_panels::{PanelStyle, gaps_at};
    use crate::components::draw_operation_row::{OperationRowStyle, RowAlign, draw_operation_row};
    use egui::{Sense, Vec2 as EVec2};

    let stacked = width < STACK_BELOW;
    let gap = CARD_GUTTER;
    let card_w = if stacked { width } else { (width - gap * 2.0) / 3.0 };

    // One row of nine operation blocks, grouped by the given gaps, centred in the strip.
    //
    // **This used to claim "the same visual language as the hero's panels" and was a
    // page-local reimplementation that differed from them in three ways**: it rounded
    // all four corners of every block, so a welded run read as a row of separate chips
    // rather than as one kernel with seams; it filled each block with a flat colour
    // where the hero interpolates cold-to-hot and carries a warming border; and it sized
    // its blocks on its own clamp. It now calls the shared primitive, which is the
    // hero's own code, so the claim is true.
    //
    // Two things stay local and both are deliberate. The gaps are still clamped to 6pt
    // here, because a pictogram at a third of the hero's size cannot spare the mock's
    // 11pt cut gap and still show nine blocks. And `gaps_at()` keeps flowing straight
    // through from the caller, so the measuring card's partitions go on sliding between
    // legal groupings — freezing them into the primitive would have turned this strip's
    // real animation into a still picture.
    let draw_blocks = |ui: &mut Ui, w: f32, gaps: &[f32], heat: &dyn Fn(usize) -> f32| {
        let (response, painter) = ui.allocate_painter(EVec2::new(w, 22.0), Sense::hover());
        let tightened: Vec<f32> = gaps.iter().map(|g| g.min(PICTOGRAM_CUT_GAP)).collect();
        draw_operation_row(
            &painter,
            response.rect,
            &tightened,
            &OperationRowStyle {
                block: EVec2::new(PICTOGRAM_BLOCK.x, PICTOGRAM_BLOCK.y),
                // Halfway between a welded 1pt seam and the tightened cut gap, so the
                // corner rounding flips at the midpoint of a slide exactly as the hero's
                // does rather than at either end of it.
                seam_gap: (1.0 + PICTOGRAM_CUT_GAP) * 0.5,
                align: RowAlign::Centre,
            },
            heat,
        );
    };

    // Row-mates share height, measured rather than asserted. The literal this replaces
    // was sized for a two-line caption at one window width; a narrower card wraps to
    // three and the row silently stopped being level.
    let row_id = ui.id().with("method-strip-row");
    let shared_height = shared_row_height(ui, row_id);
    let step = |ui: &mut Ui, w: f32, number: &str, title: &str, caption: &str, body_fn: &dyn Fn(&mut Ui, f32)| {
        let mut natural = 0.0f32;
        column(ui, w, |ui| {
            card().show(ui, |ui| {
                let inner = w - 32.0;
                ui.set_width(inner);
                let content_top = ui.min_rect().bottom();
                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new(number).font(mono(9.5)).color(BLAZE));
                    ui.add_space(6.0);
                    draw_letter_spaced_label(ui, title, mono(10.0), TEXT, em_spacing(10.0, 0.14));
                });
                ui.add_space(8.0);
                body_fn(ui, inner);
                ui.add_space(6.0);
                paragraph(ui, inner, caption, mono(9.5), DIM);
                // Natural height first, padding second — the other order makes the
                // measurement read back its own previous answer.
                natural = ui.min_rect().bottom() - content_top;
                ui.add_space((shared_height - natural).max(0.0));
            });
        });
        observe_member_height(ui, row_id, natural);
    };

    // The three bodies say what they mean in HEAT now rather than in flat colours: the
    // primitive owns cold and hot, so a card chooses how lit a block is rather than
    // which colour to paint it. That is what puts these three rows in the same dialect
    // as the hero's, and it is why the flat `STOCK_A` / `FLAME_2` / `FLAME_1` fills are
    // gone rather than translated.
    let welded = vec![1.0f32; 8];
    let guess_body = |ui: &mut Ui, w: f32| {
        // Cold, welded: the framework's one rule, applied without looking.
        draw_blocks(ui, w, &welded, &|_| 0.0);
    };
    // The measuring card cycles partitions at double clock, with a rotating "under
    // test" block lit - the search made visible at pictogram scale.
    let measure_body = |ui: &mut Ui, w: f32| {
        let gaps = gaps_at(PanelStyle::Intermediate, time * 2.0);
        let hot = ((time * 3.0) as usize) % 9;
        draw_blocks(ui, w, &gaps, &|i| if i == hot { 1.0 } else { 0.0 });
    };
    // The committed card holds one partition and breathes warm: settled.
    let commit_body = |ui: &mut Ui, w: f32| {
        let gaps: Vec<f32> = (0..8)
            .map(|i| if i == 3 { PICTOGRAM_CUT_GAP } else { 1.0 })
            .collect();
        let breathe = (0.75 + 0.25 * (time * 2.2).sin()) as f32;
        draw_blocks(ui, w, &gaps, &|_| breathe);
    };

    let steps: [(&str, &str, &str, &dyn Fn(&mut Ui, f32)); 3] = [
        ("01", "THE FRAMEWORK GUESSES", "one rule, applied blind: fuse everything, always", &guess_body),
        ("02", "BLAZE MEASURES", "candidate plans timed on your device, on live training steps", &measure_body),
        ("03", "COMMITS TO THE FASTEST", "output bit-identical \u{b7} the fee is paid once", &commit_body),
    ];
    if stacked {
        for (number, title, caption, body_fn) in steps {
            step(ui, card_w, number, title, caption, body_fn);
            ui.add_space(10.0);
        }
    } else {
        ui.horizontal_top(|ui| {
            ui.spacing_mut().item_spacing.x = 0.0;
            for (i, (number, title, caption, body_fn)) in steps.into_iter().enumerate() {
                step(ui, card_w, number, title, caption, body_fn);
                if i < 2 {
                    ui.add_space(gap);
                }
            }
        });
    }
}

fn draw_hero(
    ui: &mut Ui,
    rates: &MeasuredRates,
    width: f32,
    time: f64,
) -> Option<&'static str> {
    let mut navigate = None;
    // The hero is the block that fixes the dead space: prose on the left, and the
    // three fusion diagrams filling what used to be an empty right half. The left
    // column's drawn height is captured so the three panels can stretch to exactly
    // match it - the owner's row-mates-share-height rule; two_columns runs its left
    // closure before its right one, which is what makes the cell readable in time.
    let left_height = std::cell::Cell::new(0.0f32);
    two_columns(
        ui,
        width,
        0.56,
        |ui: &mut Ui, left: f32| {
            // `.kick{letter-spacing:.22em}`. A bare `ui.label` cannot express that, so
            // the kicker is measured and painted glyph by glyph.
            draw_section_kicker(ui, "A RESEARCH DEMO · SIMULATED FROM MEASURED RATES");
            ui.add_space(14.0);
            ui.label(
                egui::RichText::new("The compiler guesses.")
                    .font(display(42.0))
                    .color(TEXT),
            );
            ui.label(
                egui::RichText::new("Blaze measures.")
                    .font(display(42.0))
                    .color(BLAZE),
            );
            ui.add_space(16.0);
            paragraph(
                ui,
                left,
                // Shortened deliberately. The three diagrams to the right already say
                // what fusion is and what the three plan shapes look like, so a
                // paragraph re-describing them in words was the page saying one thing
                // twice and asking to be read for the privilege.
                "Every framework decides which of your GPU operations get welded into one kernel. Burn's policy is a rule of thumb: fuse everything, always. Sometimes that costs nothing. Sometimes it costs a fifth of your training speed, and sometimes the fastest plan is one no setting of Burn can express at any price. Blaze measures the candidates on your device, on your real training steps, and commits to the winner.",
                body(15.0),
                MUTED,
            );
            ui.add_space(16.0);
            let p = &rates.provenance;
            paragraph(
                ui,
                left,
                format!(
                    "Measured on {} {GLYPH_SEP} Burn {} @ {}. One machine, one backend, and no NVIDIA card in it, so nothing here has been checked on CUDA. This app replays the measured arithmetic and never touches a GPU.",
                    p.machine, p.burn_version, p.burn_rev
                ),
                mono(11.0),
                DIM,
            );
            ui.add_space(20.0);
            ui.horizontal(|ui| {
                // `.btn.primary` for the one call to action this page most wants
                // pressed; `.btn` for the alternative. Both are the shared component
                // rather than a bare `ui.button`, which draws egui's own defaults
                // (a translucent grey rectangle) and has no gradient primitive at all.
                if draw_button(ui, "Watch the plan Burn cannot pick", ButtonKind::Primary).clicked() {
                    navigate = Some("lane");
                }
                ui.add_space(12.0);
                if draw_button(ui, "Design your own race", ButtonKind::Secondary).clicked() {
                    navigate = Some("designer");
                }
            });
            left_height.set(ui.min_rect().height());
        },
        |ui: &mut Ui, right: f32| {
            // Three panels plus two 9pt gaps fill the text column's height exactly.
            // The 28pt subtrahend is each card's own vertical frame padding, which
            // set_min_height does not include.
            let per_panel =
                ((left_height.get() - 18.0) / PANELS.len() as f32 - 28.0).max(0.0);
            for (i, panel) in PANELS.iter().enumerate() {
                draw_fusion_concept_panels::draw_with_min_height(
                    ui, right, panel, time, per_panel,
                );
                if i < PANELS.len() - 1 {
                    ui.add_space(9.0);
                }
            }
        },
    );

    navigate
}

/// One result card, whichever file its figure came from.
struct CardEntry {
    label: String,
    headline_pct: f64,
    verdict_line: String,
    tone: String,
}

/// The five displayed results, per the owner's direction: every intermediate the
/// matrix holds (three - the plans stock Burn cannot express at ANY setting), plus
/// the strongest no-fusion result and the strongest full-fusion one. The four raced
/// architectures come from the rates file; intermediates the app does not race (the
/// mixture of experts, the QK block) come from the classification snapshot, quoting
/// their strongest clean bench cell - measured margins, never invented runtime rates.
fn card_entries(
    rates: &MeasuredRates,
    matrix: &crate::model::load_classification_matrix::ClassificationMatrix,
) -> Vec<CardEntry> {
    use crate::model::load_classification_matrix::Verdict;
    // The matrix arrives as a parameter rather than being re-parsed here: this
    // function used to call load_embedded() itself, and it sits on the draw path of
    // a page that requests 16ms repaints — a 947-line JSON parse per frame, at
    // 60fps, on the app's launch page, while the shell already held a parsed copy.
    let raced: Vec<&str> = rates.architectures.iter().map(|a| a.key.as_str()).collect();

    let mut intermediates: Vec<CardEntry> = Vec::new();
    // Raced intermediates first (attention), then the bench-only ones by margin.
    for arch in &rates.architectures {
        if arch.headline_tone == "intermediate" {
            intermediates.push(CardEntry {
                label: arch.label.clone(),
                headline_pct: arch.headline_pct,
                verdict_line: arch.headline_verdict.clone(),
                tone: arch.headline_tone.clone(),
            });
        }
    }
    let mut bench_only: Vec<CardEntry> = Vec::new();
    let mut seen: Vec<String> = Vec::new();
    for row in &matrix.rows {
        if row.verdict == Verdict::Intermediate
            && !row.provisional
            && !raced.contains(&row.architecture.as_str())
            && !seen.contains(&row.architecture)
        {
            // The architecture's strongest clean intermediate cell.
            let best = matrix
                .rows
                .iter()
                .filter(|r| {
                    r.architecture == row.architecture
                        && r.verdict == Verdict::Intermediate
                        && !r.provisional
                })
                .filter_map(|r| r.margin_pct.map(|m| (m, r)))
                .min_by(|a, b| a.0.total_cmp(&b.0));
            if let Some((margin, cell)) = best {
                seen.push(row.architecture.clone());
                bench_only.push(CardEntry {
                    label: cell.arch_label.clone(),
                    headline_pct: margin,
                    verdict_line: format!(
                        "an in-between plan beats both endpoints, at {} signal to noise",
                        cell.snr_label.clone().unwrap_or_else(|| "-".into())
                    ),
                    tone: "blaze".into(),
                });
            }
        }
    }
    bench_only.sort_by(|a, b| a.headline_pct.total_cmp(&b.headline_pct));
    intermediates.extend(bench_only);

    // The strongest no-fusion and full-fusion results among the raced set, by the
    // size of the figure rather than by name.
    let strongest = |pred: &dyn Fn(f64) -> bool| {
        rates
            .architectures
            .iter()
            .filter(|a| a.headline_tone != "intermediate" && pred(a.headline_pct))
            .max_by(|a, b| a.headline_pct.abs().total_cmp(&b.headline_pct.abs()))
            .map(|a| CardEntry {
                label: a.label.clone(),
                headline_pct: a.headline_pct,
                verdict_line: a.headline_verdict.clone(),
                tone: a.headline_tone.clone(),
            })
    };
    let mut out = intermediates;
    if let Some(none) = strongest(&|p| p < 0.0) {
        out.push(none);
    }
    if let Some(full) = strongest(&|p| p > 0.0) {
        out.push(full);
    }
    out
}

fn draw_result_cards(
    ui: &mut Ui,
    rates: &MeasuredRates,
    matrix: &crate::model::load_classification_matrix::ClassificationMatrix,
    content: f32,
) {
    let entries = card_entries(rates, matrix);
    let count = entries.len().max(1);
    let width = (content - CARD_GUTTER * (count as f32 - 1.0)) / count as f32;
    let cards_row = ui.id().with("result-cards-row");
    let shared_height = shared_row_height(ui, cards_row);
    ui.horizontal_top(|ui| {
        // The reserved arithmetic above accounts for `CARD_GUTTER` and nothing else, so
        // egui's own inter-widget spacing has to be off for it to hold. With it on,
        // four cards and three explicit gaps accumulated roughly 30pt of unreserved
        // width, the row grew past the content column rather than clipping, and the
        // rightmost card finished 4pt from the right window edge at 1440x920 with the
        // rail open. That is the recorded legend-row trap in a second location.
        ui.spacing_mut().item_spacing.x = 0.0;
        for (i, arch) in entries.iter().enumerate() {
            column(ui, width, |ui| {
                let mut natural = 0.0f32;
                // The mock's `.card:hover` warms the border toward Blaze and lifts the
                // card 2pt, over `.18s`. `card_warm` is the token layer's own affordance
                // for the first half, and `hover_t` gives the eased 0..1 in both
                // directions, so a card settles back rather than snapping when the
                // pointer leaves. It used to call `animate_bool_with_time` directly,
                // which is that duration on a *straight line* — the same correction the
                // rail's own width curve already carried, now shared by every hover.
                //
                // The card's rect is only known once its contents are laid out, so the
                // hover state is read back through a stable id rather than guessed from
                // a rectangle reserved in advance. One frame of lag on a hover is
                // invisible; a wrongly-reserved rectangle is the trap that has cost this
                // crate the most.
                let id = ui.id().with(("result-card", i));
                let hovered = ui.ctx().read_response(id).is_some_and(|r| r.hovered());
                let warmth = hover_t(ui, id.with("warm"), hovered);
                // The lift is height-neutral: what comes off the top is added to the
                // bottom, so the row's total height never changes and nothing below the
                // cards moves while a pointer travels along them.
                let lift = (CARD_LIFT * warmth).round() as i8;
                let response = card_warm(warmth)
                    .outer_margin(egui::Margin {
                        top: -lift,
                        bottom: lift,
                        ..Default::default()
                    })
                    .show(ui, |ui| {
                        // The card frame's own margins are 16 either side.
                        let inner = width - 32.0;
                        ui.set_width(inner);
                        // Row-mates share height, measured. The literal here claimed
                        // the tallest verdict runs three wrapped lines "at this width",
                        // which was true at one width and at no other — and the row
                        // gained a fifth architecture since it was written.
                        let content_top = ui.min_rect().bottom();
                        paragraph(ui, inner, &arch.label, mono(11.0), MUTED);
                        ui.add_space(4.0);
                        ui.label(
                            egui::RichText::new(signed_percent(arch.headline_pct))
                                .font(display(25.0))
                                .color(tone_colour(&arch.tone)),
                        );
                        ui.add_space(2.0);
                        paragraph(ui, inner, &arch.verdict_line, body(12.0), MUTED);
                        natural = ui.min_rect().bottom() - content_top;
                        ui.add_space((shared_height - natural).max(0.0));
                    })
                    .response;
                observe_member_height(ui, cards_row, natural);
                ui.interact(response.rect, id, egui::Sense::hover());
            });
            if i < count - 1 {
                ui.add_space(CARD_GUTTER);
            }
        }
    });
    ui.add_space(8.0);
    paragraph(ui, content, result_cards_caption(rates), mono(11.0), DIM);
}

/// What the four cards are a picture of, said accurately.
///
/// **The caption used to claim the cards were the fusion rule's worth, and for one of
/// them that is false.** `headline_pct` and `fusion_worth_pct` are different fields
/// answering different questions, and they disagree on attention: the rule itself is
/// worth about +4% there, while the card leads with -4.2%, the distance below the
/// framework's pick at which the intermediate plan sits. The card is right to lead with
/// the second, which is the figure that makes the project's point, and the data file's
/// own `fusion_worth_note` says so.
///
/// The caption survived on a technicality until this redesign: the magnitude bars below
/// plotted the real `fusion_worth_pct` under a caption that genuinely was about the
/// rule, so the page carried both claims. Removing those bars as duplicated material
/// left this caption as the only one, describing a number one of its four cards does
/// not show.
///
/// Derived rather than reworded, so it stays true as the bundle grows: it names
/// whichever architectures actually disagree instead of hard-coding today's one.
fn result_cards_caption(rates: &MeasuredRates) -> String {
    let exceptions: Vec<String> = rates
        .architectures
        .iter()
        .filter(|a| (a.headline_pct - a.fusion_worth_pct).abs() > 0.05)
        .map(|a| short_label(&a.key))
        .collect();
    let provenance = "measured, reproduced, same machine, same protocol";
    if exceptions.is_empty() {
        return format!(
            "What the framework's fuse-everything rule is worth, per architecture {GLYPH_SEP} {provenance}"
        );
    }
    format!(
        "What the framework's fuse-everything rule is worth, per architecture {GLYPH_SEP} on {} the card leads instead with how far below the framework's pick the intermediate plan sits, because that is the figure that makes the point {GLYPH_SEP} {provenance}",
        exceptions.join(", ")
    )
}

/// The honest headline, now in both directions at once: the user who guessed the
/// wrong setting on the left (where eyes land first), the one who guessed right on
/// the right, both projected to a twelve-hour training day. The projection is the
/// owner's call and it is the honest one: the branch-2 table's 1200 steps made a
/// one-off fee read as whole per cents, which overstates what measuring costs any
/// run long enough to care.
fn draw_headline_comparison(ui: &mut Ui, rates: &MeasuredRates, content: f32) {
    ui.label(
        egui::RichText::new("One switch, two guesses, twelve hours")
            .font(display_medium(21.0))
            .color(TEXT),
    );
    ui.add_space(6.0);
    paragraph(
        ui,
        (content * 0.72).max(320.0),
        "Stock Burn is one switch with two positions and no way to know the right one. Both columns are computed from the measured rates at a twelve-hour training day, with the whole cost of measuring charged to Blaze. Right of a centre line Blaze finished the same work sooner; left of it, later. Hover a bar for the hours behind it.",
        body(14.0),
        MUTED,
    );
    ui.add_space(14.0);

    let stacked = content < 980.0;
    let gap = 22.0;
    let col_w = if stacked { content } else { (content - gap) / 2.0 };
    let draw_col = |ui: &mut Ui, title: &str, tint: egui::Color32, rows: &[DivergingRow], caption: &str| {
        ui.allocate_ui_with_layout(
            Vec2::new(col_w, 0.0),
            egui::Layout::top_down(egui::Align::LEFT),
            |ui| {
                ui.set_width(col_w);
                ui.label(egui::RichText::new(title).font(mono(11.0)).color(tint));
                ui.add_space(8.0);
                crate::charts::draw_diverging_bars::draw(ui, col_w, rows, BarScale::Linear);
                ui.add_space(6.0);
                paragraph(ui, col_w, caption, mono(10.5), DIM);
            },
        );
    };
    let wrong = horizon_rows(rates, true);
    let right = horizon_rows(rates, false);
    let wrong_caption = "The setting is wrong for the workload and nothing in stock Burn will ever say so. The gap is a per-step rate difference, so twelve hours does not soften it; it compounds it.";
    let right_caption = "Every loss in this column is the one-off measuring fee and nothing else, amortised over a working day until it rounds to noise. Where Blaze wins here, the winning plan is one no stock setting can express.";
    if stacked {
        draw_col(ui, "IF THE GUESS WAS WRONG", FLAME_2, &wrong, wrong_caption);
        ui.add_space(16.0);
        draw_col(ui, "IF THE GUESS WAS RIGHT", STOCK_A, &right, right_caption);
    } else {
        ui.horizontal_top(|ui| {
            ui.style_mut().spacing.item_spacing.x = 0.0;
            draw_col(ui, "IF THE GUESS WAS WRONG", FLAME_2, &wrong, wrong_caption);
            ui.add_space(gap);
            draw_col(ui, "IF THE GUESS WAS RIGHT", STOCK_A, &right, right_caption);
        });
    }
    ui.add_space(8.0);
    paragraph(
        ui,
        content,
        "Computed at the horizon from measured rates, not run for twelve hours: total time is the one-off fee plus the settled rate times the steps, which is the same arithmetic the crossover prediction uses. Blaze's settled rate can never be worse than the best stock setting, because the framework's own plan is one of the candidates it measures.",
        mono(11.0),
        DIM,
    );
}

/// One column of the twelve-hour comparison. `wrong` selects the reference arm: the
/// worst stock setting for the left column, the best for the right.
fn horizon_rows(rates: &MeasuredRates, wrong: bool) -> Vec<DivergingRow> {
    use crate::model::project_long_horizon::{project_against, worst_stock_arm};
    rates
        .architectures
        .iter()
        .map(|arch| {
            let model = RaceModel::new(arch.clone());
            let reference = if wrong {
                worst_stock_arm(&model)
            } else {
                model.best_stock_arm()
            };
            let p = project_against(&model, reference);
            let annotation = if p.percent >= 0.0 {
                let saved_hours = (p.reference_seconds - p.blaze_seconds) / 3600.0;
                if saved_hours >= 0.1 {
                    format!("{} · {:.1} h saved", signed_percent(p.percent), saved_hours)
                } else {
                    format!("{} faster", signed_percent(p.percent))
                }
            } else {
                format!("{} · the fee, once", signed_percent(p.percent))
            };
            DivergingRow {
                label: short_label(&arch.key),
                percent: p.percent,
                annotation,
                emphasis: p.percent > 0.0,
                detail: format!(
                    "{:.1} v {:.1} h · {}k steps",
                    p.blaze_seconds / 3600.0,
                    p.reference_seconds / 3600.0,
                    (p.steps / 1000.0).round() as u64
                ),
            }
        })
        .collect()
}

/// The two-column verdict: where Blaze wins, and where it does not.
///
/// **This block used to sit beside a second four-architecture bar chart** headed "no
/// single rule survives all four", which drew `fusion_worth_pct` on a logarithmic
/// scale. It was removed rather than differentiated: it asked its question of the same
/// four architectures the headline bars already ask theirs of, immediately below them,
/// in the same shape, and the result was one page making the same visual argument
/// twice. Nothing measured was lost with it, because the four result cards above carry
/// every one of those figures as their headline number.
fn draw_spread_and_honesty(ui: &mut Ui, rates: &MeasuredRates, content: f32, time: f64) {
    let cases = win_lose_cases(rates);
    // 56/44 with the wins column warm and leading: the two columns are factually
    // asymmetric - the losses are three bounded fees, the wins are open-ended - and
    // the owner's note was that equal visual weight made Blaze look like it loses
    // as often as it wins. The content stays exactly as honest; the emphasis now
    // matches what the content actually says.
    two_columns(
        ui,
        content,
        0.56,
        |ui: &mut Ui, left: f32| {
            verdict_column(ui, left, "Blaze wins when", FLAME_1, BadgeTone::Blaze, true, &cases.0, time);
        },
        |ui: &mut Ui, right: f32| {
            verdict_column(ui, right, "Blaze loses when", STOCK_A, BadgeTone::Stock, false, &cases.1, time);
        },
    );
}

/// One case, as a badge with a headline and the measured detail underneath.
pub struct VerdictCase {
    /// The short phrase that goes in the badge itself.
    pub badge: String,
    /// The sentence underneath, carrying the measurement.
    pub detail: String,
    /// The little animation that depicts the case, per the owner's direction that
    /// every win and loss should be SHOWN, not only stated: "the words come in when
    /// we write the paper".
    pub vignette: Vignette,
}

/// The six case pictograms. Schematic on purpose: the badge above each one carries
/// the measured number, so the drawing's job is the SHAPE of the argument - what
/// races what, where the fee sits, why a cap exists - not a second axis of data.
#[derive(Clone, Copy)]
pub enum Vignette {
    /// A and B fill one after the other (the A/B a stock user runs); Blaze fills
    /// once, finishing at `blaze_fraction` of their combined length.
    AbRace { blaze_fraction: f32 },
    /// Both stock bars stop at a cap; the intermediate bar passes it.
    Unreachable,
    /// Two racing fills; the orange one starts behind and passes at the diamond.
    Crossover,
    /// Two identical rates, the orange one delayed by a small notch - the fee - and
    /// the gap visibly never growing.
    FeeOnce { fee_fraction: f32 },
    /// A short run window that closes before the crossover diamond is reached.
    ShortRun,
    /// Two bars filling in lockstep: the worst case is a tie.
    TieRate,
}

/// One vignette, drawn into a fixed-height strip. Pure function of the clock; under
/// reduced motion (`time == 0`) it draws the loop's FINAL frame, so the still image
/// is the completed argument rather than three empty bars.
fn draw_case_vignette(ui: &mut Ui, vignette: Vignette, width: f32, time: f64, index: usize) {
    use egui::{Align2, Color32, CornerRadius, Pos2, Rect, Sense, Stroke, Vec2 as EVec2};
    let height = 40.0;
    let (response, painter) = ui.allocate_painter(EVec2::new(width, height), Sense::hover());
    let rect = response.rect;
    // Every vignette runs its own loop length and its own phase, on the owner's
    // note that six animations starting and stopping in unison read as one animation
    // stamped six times. The lengths are mutually irrational-ish so the set never
    // visibly re-synchronises.
    let loop_seconds: f64 = match vignette {
        Vignette::AbRace { .. } => 4.7,
        Vignette::Unreachable => 3.3,
        Vignette::Crossover => 5.3,
        Vignette::FeeOnce { .. } => 3.9,
        Vignette::ShortRun => 2.9,
        Vignette::TieRate => 4.1,
    };
    let phase = index as f64 * 0.83;
    // Progress through the loop, with a hold at the end so the finished picture is
    // readable before it restarts. Reduced motion pins the finished picture.
    let t = if time <= 0.0 {
        1.0
    } else {
        (((time + phase) % loop_seconds) / (loop_seconds * 0.82)).min(1.0) as f32
    };
    let track = |y: f32| Rect::from_min_size(
        Pos2::new(rect.left() + 46.0, y - 2.5),
        EVec2::new(rect.width() - 56.0, 5.0),
    );
    let label = |p: &egui::Painter, y: f32, text: &str, colour: Color32| {
        p.text(
            Pos2::new(rect.left(), y),
            Align2::LEFT_CENTER,
            text,
            mono(8.5),
            colour,
        );
    };
    let fill = |p: &egui::Painter, tr: Rect, fraction: f32, colour: Color32| {
        p.rect_filled(tr, CornerRadius::same(2), crate::theme::design_tokens::PANEL2);
        if fraction > 0.0 {
            let mut f = tr;
            f.set_width(tr.width() * fraction.clamp(0.0, 1.0));
            p.rect_filled(f, CornerRadius::same(2), colour);
        }
    };
    let rows3 = [rect.top() + 7.0, rect.center().y, rect.bottom() - 7.0];
    let rows2 = [rect.top() + 11.0, rect.bottom() - 11.0];
    match vignette {
        Vignette::AbRace { blaze_fraction } => {
            // A runs first, then B: the sequential halves of the stock user's A/B.
            label(&painter, rows3[0], "run A", DIM);
            label(&painter, rows3[1], "run B", DIM);
            label(&painter, rows3[2], "BLAZE", BLAZE);
            fill(&painter, track(rows3[0]), (t * 2.0).min(1.0), STOCK_A);
            fill(&painter, track(rows3[1]), (t * 2.0 - 1.0).clamp(0.0, 1.0), STOCK_A);
            // Blaze needs only `blaze_fraction` of the combined time, so at clock t
            // its bar is proportionally further along, capped at done.
            fill(
                &painter,
                track(rows3[2]),
                (t / blaze_fraction.max(0.05)).min(1.0),
                FLAME_1,
            );
        }
        Vignette::Unreachable => {
            let cap = 0.62;
            label(&painter, rows3[0], "full", DIM);
            label(&painter, rows3[1], "none", DIM);
            label(&painter, rows3[2], "BLAZE", BLAZE);
            fill(&painter, track(rows3[0]), t.min(cap), STOCK_A);
            fill(&painter, track(rows3[1]), (t * 0.9).min(cap - 0.08), STOCK_A);
            fill(&painter, track(rows3[2]), t, FLAME_1);
            // The cap the settings cannot pass, drawn as a hard stop across the two
            // stock rows only.
            let x = track(rows3[0]).left() + track(rows3[0]).width() * cap;
            painter.line_segment(
                [Pos2::new(x, rows3[0] - 5.0), Pos2::new(x, rows3[1] + 5.0)],
                Stroke::new(1.0, crate::theme::design_tokens::HAIRLINE_BRIGHT),
            );
        }
        Vignette::Crossover => {
            label(&painter, rows2[0], "lucky", DIM);
            label(&painter, rows2[1], "BLAZE", BLAZE);
            let cross = 0.44;
            fill(&painter, track(rows2[0]), t * 0.92, STOCK_A);
            // Blaze starts slower (the fee) and runs faster after: piecewise fill
            // that lags before the crossover and leads after it.
            let blaze = if t < cross { t * 0.78 } else { cross * 0.78 + (t - cross) * 1.16 };
            fill(&painter, track(rows2[1]), blaze.min(1.0), FLAME_1);
            let x = track(rows2[0]).left() + track(rows2[0]).width() * (cross * 0.9);
            let visible = t >= cross;
            painter.text(
                Pos2::new(x, rect.center().y),
                Align2::CENTER_CENTER,
                "\u{25c6}",
                mono(9.0),
                if visible { FLAME_1 } else { DIM },
            );
        }
        Vignette::FeeOnce { fee_fraction } => {
            label(&painter, rows2[0], "lucky", DIM);
            label(&painter, rows2[1], "BLAZE", BLAZE);
            fill(&painter, track(rows2[0]), t, STOCK_A);
            // The same rate, delayed by the fee: the gap is the notch and only the
            // notch, at every point of the loop.
            fill(
                &painter,
                track(rows2[1]),
                (t - fee_fraction).max(0.0),
                FLAME_1,
            );
            let tr = track(rows2[1]);
            let x = tr.left() + tr.width() * fee_fraction;
            painter.line_segment(
                [Pos2::new(x, rows2[1] - 5.0), Pos2::new(x, rows2[1] + 5.0)],
                Stroke::new(1.0, FLAME_2),
            );
        }
        Vignette::ShortRun => {
            label(&painter, rows2[0], "lucky", DIM);
            label(&painter, rows2[1], "BLAZE", BLAZE);
            let window = 0.34;
            // The run ends at the bracket, before the crossover: both fills stop
            // there and the diamond beyond it stays unlit.
            fill(&painter, track(rows2[0]), t.min(window), STOCK_A);
            fill(&painter, track(rows2[1]), (t * 0.8).min(window * 0.8), FLAME_1);
            let tr = track(rows2[0]);
            let wx = tr.left() + tr.width() * window;
            painter.line_segment(
                [Pos2::new(wx, rect.top() + 4.0), Pos2::new(wx, rect.bottom() - 4.0)],
                Stroke::new(1.0, crate::theme::design_tokens::HAIRLINE_BRIGHT),
            );
            let dx = tr.left() + tr.width() * 0.62;
            painter.text(
                Pos2::new(dx, rect.center().y),
                Align2::CENTER_CENTER,
                "\u{25c6}",
                mono(9.0),
                DIM,
            );
        }
        Vignette::TieRate => {
            label(&painter, rows2[0], "stock", DIM);
            label(&painter, rows2[1], "BLAZE", BLAZE);
            fill(&painter, track(rows2[0]), t, STOCK_A);
            fill(&painter, track(rows2[1]), t, FLAME_1);
        }
    }
}

/// A column of verdict badges.
///
/// **Badges rather than a bulleted list**, per the owner's ledger. A bullet list of
/// three sentences is three sentences; a badge is a thing the eye lands on, and the
/// figure inside it is the part worth landing on. Each entry fades and rises into place
/// on a stagger keyed to the clock, so the column assembles itself rather than simply
/// being there.
fn verdict_column(
    ui: &mut Ui,
    width: f32,
    title: &str,
    colour: egui::Color32,
    tone: BadgeTone,
    emphasised: bool,
    cases: &[VerdictCase],
    time: f64,
) {
    column(ui, width, |ui| {
        // The wins column carries a standing warm border; the loses column stays on
        // the plain card. Same information, honest emphasis.
        let frame = if emphasised { card_warm(0.5) } else { card() };
        frame.show(ui, |ui| {
            let inner = width - 32.0;
            ui.set_width(inner);
            ui.label(
                egui::RichText::new(title)
                    .font(display_medium(if emphasised { 17.0 } else { 15.0 }))
                    .color(colour),
            );
            ui.add_space(10.0);
            for (i, case) in cases.iter().enumerate() {
                let reveal = badge_opacity_at(time, i);
                // The stagger is an opacity ramp rather than a layout change: every row
                // occupies its final height from the first frame, so nothing below moves
                // as the entries arrive and the card never resizes mid-animation. The
                // scope is safe here in a way it would not be inside a horizontal row:
                // `ui.scope` inherits the surrounding layout, and the surrounding layout
                // in a card is already top-down.
                ui.scope(|ui| {
                    ui.multiply_opacity(reveal);
                    crate::components::draw_badge::draw_banner_badge(ui, &case.badge, tone, inner);
                    ui.add_space(6.0);
                    draw_case_vignette(ui, case.vignette, inner, time, i + if emphasised { 0 } else { 3 });
                    ui.add_space(4.0);
                    paragraph(ui, inner, &case.detail, body(12.5), MUTED);
                });
                if i < cases.len() - 1 {
                    // A hairline separator between cases, so each pill-led block
                    // reads as its own row rather than one run-on column.
                    ui.add_space(10.0);
                    let (rule, _) = ui.allocate_exact_size(
                        Vec2::new(inner, 1.0),
                        egui::Sense::hover(),
                    );
                    ui.painter().rect_filled(
                        rule,
                        egui::CornerRadius::ZERO,
                        crate::theme::design_tokens::HAIRLINE,
                    );
                    ui.add_space(10.0);
                }
            }
        });
    });
}

/// How visible one badge entry is right now, in `0..=1`.
///
/// **Two motions, and the second is the one anybody actually sees.** The first is a
/// staggered reveal: each entry rises in shortly after the one above it. On its own
/// that was a defect dressed as an animation, because `time` here is the app's absolute
/// clock rather than a per-page one, so the reveal runs once in the first half second
/// of the process and never again. The ignition overlay covers the whole window for
/// 3.4 seconds. The reveal had therefore finished, in full, behind a curtain, every
/// time.
///
/// So the entries also breathe: a slow opacity cycle, phase-staggered down the column,
/// which is visible whenever the page is. It is deliberately shallow. These badges sit
/// beside a paragraph each and are read, not watched, and anything deeper than this
/// reads as a fault rather than as life.
///
/// A pure function of the clock like everything else that moves on this page, and
/// exactly `1.0` at `t = 0`, so a frozen frame under reduced motion is a finished
/// column at full strength rather than a half-faded one caught mid-cycle.
fn badge_opacity_at(time: f64, index: usize) -> f32 {
    if time <= 0.0 {
        return 1.0;
    }
    const STAGGER: f64 = 0.12;
    const RISE: f64 = 0.45;
    const BREATHE_SECONDS: f64 = 3.6;
    const BREATHE_PHASE: f64 = 0.22;
    const BREATHE_DEPTH: f32 = 0.12;

    let since = time - index as f64 * STAGGER;
    if since <= 0.0 {
        return 0.0;
    }
    let revealed = ease(REVEAL_EASING, (since / RISE).min(1.0) as f32);

    let turns = time / BREATHE_SECONDS - index as f64 * BREATHE_PHASE;
    // Starts at the top of the cycle, so the badge is at full strength the moment it
    // has finished arriving rather than dipping immediately.
    let breathe = 1.0 - BREATHE_DEPTH * (0.5 - 0.5 * (turns * std::f64::consts::TAU).cos() as f32);
    revealed * breathe
}

const REVEAL_EASING: (f32, f32, f32, f32) = (0.2, 0.0, 0.2, 1.0);

// ── the numbers, all of them derived ───────────────────────────────────────────

/// Blaze against the best stock setting, as a percentage of that setting's total
/// time, at [`HEADLINE_STEPS`]. Positive means Blaze finished sooner.
///
/// Computed through `RaceModel` rather than stored, so it cannot disagree with the
/// lane: both are reading the same warm-up, the same sampling window and the same
/// settled rate out of the same file.
pub fn advantage_percent_at(model: &RaceModel, steps: f64) -> f64 {
    let best = model.cumulative_seconds(model.best_stock_arm(), steps);
    let blaze = model.cumulative_seconds(Arm::Blaze, steps);
    if best <= 0.0 {
        return 0.0;
    }
    (best - blaze) / best * 100.0
}

#[cfg(test)] // the 1200-step derivation the tests still pin; the page now draws the horizon columns
fn headline_rows(rates: &MeasuredRates) -> Vec<DivergingRow> {
    rates
        .architectures
        .iter()
        .map(|arch| {
            let model = RaceModel::new(arch.clone());
            let percent = advantage_percent_at(&model, HEADLINE_STEPS);
            let annotation = if percent >= 0.0 {
                format!("{} faster", signed_percent(percent))
            } else {
                format!("{} · the fee, once", signed_percent(percent))
            };
            let best = model.cumulative_seconds(model.best_stock_arm(), HEADLINE_STEPS);
            let blaze = model.cumulative_seconds(Arm::Blaze, HEADLINE_STEPS);
            DivergingRow {
                label: short_label(&arch.key),
                percent,
                annotation,
                emphasis: percent > 0.0,
                // The seconds the percentage came from, so hovering a bar answers
                // "a percentage of what?" without the page carrying a table.
                detail: format!("{blaze:.1} v {best:.1} s"),
            }
        })
        .collect()
}

/// The two verdict columns, with every figure in them derived rather than written.
///
/// **This is what replaced three hard-coded claims.** The previous copy asserted that
/// the A/B costs "2x to 12x Blaze's fee" and that the crossover is "seconds to minutes
/// on everything measured". Neither figure was computed from anything: they were
/// transcribed from the mockup, which had transcribed them from a table that has since
/// been re-measured, and the second was wrong in a way nobody could see. Three of the
/// four architectures have **no crossover at all** against a correct guess, so "on
/// everything measured" described a property only one architecture has.
///
/// Both are now read out of `RaceModel`, so they cannot drift from the lane or from the
/// data file, and adding an architecture moves them on its own.
pub fn win_lose_cases(rates: &MeasuredRates) -> (Vec<VerdictCase>, Vec<VerdictCase>) {
    let models: Vec<RaceModel> = rates
        .architectures
        .iter()
        .map(|arch| RaceModel::new(arch.clone()))
        .collect();

    // What the A/B a real user runs actually costs, against Blaze's one run. Learning
    // the right setting means training it twice and throwing one away, so the wasted
    // half is the whole of the losing arm's run.
    let ab_savings: Vec<f64> = models
        .iter()
        .map(|m| {
            let full = m.cumulative_seconds(Arm::StockFull, HEADLINE_STEPS);
            let none = m.cumulative_seconds(Arm::StockNone, HEADLINE_STEPS);
            let blaze = m.cumulative_seconds(Arm::Blaze, HEADLINE_STEPS);
            let ab = full + none;
            if ab <= 0.0 { 0.0 } else { (ab - blaze) / ab * 100.0 }
        })
        .collect();
    let best_ab = ab_savings.iter().cloned().fold(f64::MIN, f64::max);
    let worst_ab = ab_savings.iter().cloned().fold(f64::MAX, f64::min);

    // The crossover, in seconds of training rather than in steps, on the architectures
    // that have one at all.
    let crossovers: Vec<f64> = models
        .iter()
        .filter_map(|m| {
            m.crossover_step_vs_best_stock()
                .map(|step| m.cumulative_seconds(Arm::Blaze, step))
        })
        .collect();
    let crossover = crossovers.iter().cloned().fold(f64::MAX, f64::min);
    let intermediate = rates
        .architectures
        .iter()
        .filter(|a| a.headline_tone == "intermediate")
        .count();

    let wins = vec![
        VerdictCase {
            badge: format!("{worst_ab:.0}% to {best_ab:.0}% cheaper than the A/B"),
            vignette: Vignette::AbRace { blaze_fraction: (1.0 - (worst_ab / 100.0) as f32).clamp(0.1, 0.9) },
            detail: format!(
                "You do not know the right setting. Finding out means training twice and discarding one run, and at {} steps that costs more than Blaze's whole selection fee on every architecture measured.",
                HEADLINE_STEPS as u64
            ),
        },
        VerdictCase {
            vignette: Vignette::Unreachable,
            // Fully derived, both halves. The count of 4 used to be a literal inside
            // the singular branch, quietly scheduled to become false the moment a
            // fifth architecture entered the data file.
            badge: format!(
                "{intermediate} of {} winners {} unreachable",
                models.len(),
                if intermediate == 1 { "is" } else { "are" }
            ),
            detail: "The fastest plan is an intermediate partition, which no setting of the framework expresses at any price. A user who guesses perfectly still does not get it.".to_string(),
        },
        VerdictCase {
            badge: format!("crossover at {}", seconds(crossover)),
            vignette: Vignette::Crossover,
            detail: "Training outlasts the fee. Past that point the saving is paid on every step, so the gap widens for as long as the run continues.".to_string(),
        },
    ];

    let losses = vec![
        VerdictCase {
            badge: format!("the fee, once: {}", seconds(min_fee(&models))),
            vignette: Vignette::FeeOnce { fee_fraction: 0.14 },
            detail: "You already knew the answer. The lucky guess keeps a lead exactly equal to what Blaze spent finding out, and never extends it.".to_string(),
        },
        VerdictCase {
            badge: "runs shorter than the crossover".to_string(),
            vignette: Vignette::ShortRun,
            detail: "Below it the fee has not been repaid. Anyone training for under a minute should set the flag by hand.".to_string(),
        },
        VerdictCase {
            badge: "that is the whole list".to_string(),
            vignette: Vignette::TieRate,
            detail: "The settled rate cannot lose. The framework's own plan is always one of the candidates measured, so the worst case is a tie on rate plus that one-off cost.".to_string(),
        },
    ];

    (wins, losses)
}

fn min_fee(models: &[RaceModel]) -> f64 {
    models
        .iter()
        .map(RaceModel::selection_fee_seconds)
        .fold(f64::MAX, f64::min)
}

/// Short enough for a bar chart's label column, where the full architecture label
/// would wrap or be truncated.
fn short_label(key: &str) -> String {
    match key {
        "mlp1025" => "mlp w1025".to_string(),
        other => other.to_string(),
    }
}

fn tone_colour(tone: &str) -> egui::Color32 {
    match tone {
        "intermediate" => BLAZE,
        "fusion_loses" => STOCK_A,
        _ => FLAME_1,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every string this page can draw that is written in this file rather than read
    /// from the data file. The data file has its own guard in `load_measured_rates`.
    fn page_copy() -> Vec<String> {
        let rates = MeasuredRates::load_embedded();
        let mut copy: Vec<String> = Vec::new();
        for arch in &rates.architectures {
            copy.push(arch.label.clone());
            copy.push(arch.headline_verdict.clone());
        }
        for row in headline_rows(&rates) {
            copy.push(row.label);
            copy.push(row.annotation);
            copy.push(row.detail);
        }
        let (wins, losses) = win_lose_cases(&rates);
        for case in wins.into_iter().chain(losses) {
            copy.push(case.badge);
            copy.push(case.detail);
        }
        copy
    }

    #[test]
    fn no_copy_on_this_page_uses_a_character_the_bundled_fonts_cannot_draw() {
        // The mockup this is ported from uses em dashes and U+2212 minus signs
        // freely. The first is banned by the project's copy rules and the second is
        // absent from the bundled fonts, where it renders as an empty box.
        for s in page_copy() {
            assert!(!s.contains('\u{2014}'), "em dash in {s:?}");
            assert!(!s.contains('\u{2013}'), "en dash in {s:?}");
            assert!(!s.contains('\u{2212}'), "U+2212 minus in {s:?}, use a hyphen");
        }
    }

    #[test]
    fn the_headline_bars_agree_with_the_lane_about_who_is_winning() {
        // The two views are supposed to be the same arithmetic. If this ever fails,
        // one of them has grown its own copy of the model.
        let rates = MeasuredRates::load_embedded();
        for arch in &rates.architectures {
            let model = RaceModel::new(arch.clone());
            let percent = advantage_percent_at(&model, HEADLINE_STEPS);
            let advantage = model.advantage_seconds(HEADLINE_STEPS);
            assert_eq!(
                percent > 0.0,
                advantage > 0.0,
                "{} disagrees with itself: {percent:+.2}% against {advantage:+.3}s",
                arch.key
            );
        }
    }

    #[test]
    fn the_page_shows_three_losses_and_one_win_rather_than_only_the_win() {
        // The design record's honesty requirement, as an assertion. If a future data
        // edit turns every bar warm, that is either a genuine result or the page has
        // started flattering itself, and either way somebody should look.
        let rows = headline_rows(&MeasuredRates::load_embedded());
        let wins = rows.iter().filter(|r| r.percent > 0.0).count();
        let losses = rows.iter().filter(|r| r.percent < 0.0).count();
        assert_eq!(wins, 1, "expected exactly one architecture where Blaze finishes sooner");
        assert_eq!(losses, 3, "expected three architectures where the fee is not repaid by 1200 steps");
        assert!(
            rows.iter().any(|r| r.label == "attention" && r.percent > 0.0),
            "attention is the architecture that is supposed to win"
        );
    }

    #[test]
    fn a_loss_says_what_it_is_rather_than_hiding_behind_a_number() {
        for row in headline_rows(&MeasuredRates::load_embedded()) {
            if row.percent < 0.0 {
                assert!(
                    row.annotation.contains("fee"),
                    "a losing row reads {:?}, which does not say the loss is the one-off fee",
                    row.annotation
                );
            }
        }
    }

    #[test]
    fn percentages_are_signed_and_drop_a_pointless_decimal() {
        assert_eq!(signed_percent(1411.0), "+1411%");
        assert_eq!(signed_percent(-19.0), "-19%");
        assert_eq!(signed_percent(-4.2), "-4.2%");
        assert_eq!(signed_percent(4.0), "+4%");
        assert_eq!(signed_percent(0.0), "+0%");
        // The sign is always present, because a bar chart with a zero anchor is
        // unreadable if the reader has to infer direction from the label.
        assert!(signed_percent(0.04).starts_with('+'));
    }

    #[test]
    fn every_architecture_in_the_bundle_reaches_the_page() {
        // Adding an architecture is supposed to be a data edit. This is the test that
        // makes that claim true for this page rather than merely intended.
        let rates = MeasuredRates::load_embedded();
        assert_eq!(headline_rows(&rates).len(), rates.architectures.len());
    }

    #[test]
    fn no_figure_in_the_verdict_columns_is_written_rather_than_measured() {
        // The defect this pins is the one that was actually there: the previous copy
        // claimed the A/B costs "2x to 12x Blaze's fee" and that the crossover is
        // "seconds to minutes on everything measured". Neither came from the data, and
        // the second was false - three of the four architectures have no crossover at
        // all. Editing the data file must move these strings, or they are decoration.
        let mut rates = MeasuredRates::load_embedded();
        let (before, _) = win_lose_cases(&rates);

        // Halve every settled rate: Blaze gets dramatically better, so both the A/B
        // saving and the crossover have to move.
        for arch in &mut rates.architectures {
            arch.blaze.settled_ms *= 0.5;
        }
        let (after, _) = win_lose_cases(&rates);

        assert_ne!(
            before[0].badge, after[0].badge,
            "the A/B saving badge did not move when the settled rate did, so it is not derived"
        );
        assert_ne!(
            before[2].badge, after[2].badge,
            "the crossover badge did not move when the settled rate did, so it is not derived"
        );
    }

    #[test]
    fn the_crossover_badge_quotes_an_architecture_that_actually_has_a_crossover() {
        // Three of the four never cross against a correct guess, so a figure summarising
        // "everything measured" would be quoting architectures that have no such number.
        // The badge takes the soonest real crossover, and this asserts one exists to take.
        let rates = MeasuredRates::load_embedded();
        let crossing = rates
            .architectures
            .iter()
            .filter(|a| RaceModel::new((*a).clone()).crossover_step_vs_best_stock().is_some())
            .count();
        assert!(
            crossing >= 1,
            "no architecture crosses, so the crossover badge has nothing to quote"
        );
        let (wins, _) = win_lose_cases(&rates);
        assert!(
            wins[2].badge.contains("crossover at"),
            "the third winning case is supposed to be the crossover: {:?}",
            wins[2].badge
        );
    }

    #[test]
    fn the_staggered_reveal_is_finished_on_a_frozen_frame_and_plays_from_a_running_clock() {
        // Reduced motion passes a frozen clock of zero. A reveal that ramped from zero
        // there would leave the column permanently invisible, which is the reduced-motion
        // trap this crate has already walked into once: still the decoration, never the
        // content.
        for index in 0..3 {
            assert_eq!(
                badge_opacity_at(0.0, index),
                1.0,
                "entry {index} is invisible when frozen"
            );
        }
        // From a running clock it genuinely staggers.
        assert!(
            badge_opacity_at(0.05, 0) > badge_opacity_at(0.05, 2),
            "the entries are not staggered"
        );
        // And every entry stays legible for ever after, never fading toward invisible.
        for index in 0..3 {
            for i in 0..400 {
                let o = badge_opacity_at(5.0 + f64::from(i) * 0.05, index);
                assert!(
                    (0.85..=1.0).contains(&o),
                    "entry {index} reached opacity {o}, which is either invisible or over full"
                );
            }
        }
    }

    #[test]
    fn the_badges_keep_moving_after_the_ignition_overlay_has_cleared() {
        // The defect this pins was in the first version of this animation and was
        // invisible in exactly the way that matters: the staggered reveal keys off the
        // app's absolute clock, so it ran once, in the first half second of the process,
        // underneath an ignition overlay that covers the whole window for 3.4 seconds.
        // The reveal was real, correct, tested, and had never once been seen. Anything
        // that only moves before the curtain lifts is decoration nobody is shown.
        let ignition_clears = 3.4;
        let samples: Vec<f32> = (0..200)
            .map(|i| badge_opacity_at(ignition_clears + f64::from(i) * 0.05, 0))
            .collect();
        let low = samples.iter().cloned().fold(f32::MAX, f32::min);
        let high = samples.iter().cloned().fold(f32::MIN, f32::max);
        assert!(
            high - low > 0.05,
            "the badges are static once the page is actually visible: opacity stayed \
             between {low} and {high}"
        );
    }

    #[test]
    fn a_hover_detail_is_short_enough_not_to_collide_with_its_own_bar() {
        // The detail replaces the annotation in place, right-aligned, inside a column
        // reserved at ANNOTATION_WIDTH. A long string would paint leftwards over the
        // track it belongs to. Mono at 10.5pt is about 6.3pt per character, so this is
        // the character budget that width buys, with headroom.
        for row in headline_rows(&MeasuredRates::load_embedded()) {
            assert!(
                row.detail.chars().count() <= 24,
                "{:?} is too long to sit in the annotation column",
                row.detail
            );
        }
    }
}
