//! Placeholder pages for the four sections a later pass will build.
//!
//! A stub says what will be there and admits it is not there yet. That is deliberately
//! different from an empty page, which reads as a bug, and from a half-built page,
//! which reads as the finished thing done badly.

use crate::design_tokens::{DIM, MUTED, TEXT, body, card, display, mono};
use egui::{Align, Layout, Ui, Vec2};

pub struct StubPage {
    pub title: &'static str,
    pub summary: &'static str,
    pub planned: &'static [&'static str],
}

pub fn render(ui: &mut Ui, stub: &StubPage) {
    // Bounded explicitly, and shrunk to fit a narrow window. A wrapping label needs a
    // width to wrap inside; `vertical_centered` with a max width alone let the summary
    // run past the right edge at the minimum window size.
    let width = 640f32.min(ui.available_width() - 40.0).max(280.0);
    ui.add_space(64.0);
    ui.horizontal_top(|ui| {
        let indent = ((ui.available_width() - width) * 0.5).max(0.0);
        ui.add_space(indent);
        ui.allocate_ui_with_layout(
            Vec2::new(width, 0.0),
            Layout::top_down(Align::LEFT),
            |ui: &mut Ui| {
                ui.set_width(width);
                ui.label(egui::RichText::new(stub.title).font(display(24.0)).color(TEXT));
                ui.add_space(10.0);
                wrapped(ui, width, stub.summary, body(14.0), MUTED);
                ui.add_space(22.0);
                card().show(ui, |ui| {
                    let inner = width - 32.0;
                    ui.set_width(inner);
                    ui.label(
                        egui::RichText::new("NOT BUILT YET · PLANNED CONTENTS")
                            .font(mono(10.0))
                            .color(DIM),
                    );
                    ui.add_space(8.0);
                    for line in stub.planned {
                        // The bullet is part of the string. A wrapping label placed
                        // beside another widget has no width to wrap inside and
                        // collapses into a column of single words.
                        wrapped(ui, inner, &format!("·  {line}"), body(12.5), MUTED);
                        ui.add_space(4.0);
                    }
                });
            },
        );
    });
}

fn wrapped(ui: &mut Ui, width: f32, text: &str, font: egui::FontId, colour: egui::Color32) {
    ui.allocate_ui_with_layout(
        Vec2::new(width, 0.0),
        Layout::top_down(Align::LEFT),
        |ui: &mut Ui| {
            ui.set_width(width);
            ui.add(egui::Label::new(egui::RichText::new(text).font(font).color(colour)).wrap());
        },
    );
}
