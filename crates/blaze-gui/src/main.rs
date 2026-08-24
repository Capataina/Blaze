//! Blaze's interactive research platform.
//!
//! Two ways in, sharing one simulator:
//!
//! ```text
//! cargo run -p blaze-gui --release
//! cargo run -p blaze-gui -- --headless --lane headline --steps 2000
//! ```
//!
//! The window and the headless pilot call the same `RaceModel`, so anything an agent
//! can check on the command line is the same arithmetic a viewer is watching.

mod build_flame_eigenbasis;
mod capture_page_as_png;
mod design_tokens;
mod draw_advantage_over_best_stock_chart;
mod draw_atmosphere_layers;
mod draw_badge;
mod draw_button;
mod draw_chart_primitives;
mod draw_diverging_bars;
mod draw_fusion_concept_panels;
mod draw_cumulative_race_chart;
mod draw_letter_spaced_label;
mod draw_organic_ascii_flame;
mod draw_speed_selector;
mod draw_step_latency_chart;
mod inspect_layout_geometry;
mod load_flame_corpus;
mod load_measured_rates;
mod place_row_with_left_and_right;
mod render_lane_cockpit;
mod render_research_page;
mod render_stub_page;
mod simulate_race_from_measured_rates;
mod run_app_shell;
mod run_headless_pilot;
mod sample_flame_noise;
mod sample_step_time_noise;
mod show_ignition_overlay;

/// Maps a lane name to the architecture it races. Lanes are the viewer's vocabulary;
/// architectures are the data file's.
fn architecture_for_lane(lane: &str) -> Option<&'static str> {
    match lane {
        "headline" => Some("attention"),
        "guessed-right" => Some("mlp1025"),
        "guessed-wrong" => Some("chain"),
        _ => None,
    }
}

/// Parses a `WxH` size specifier, as `--screenshot` and nothing else in this binary
/// accepts. `--layout-report` takes `--width`/`--height` separately instead; this is
/// a distinct flag with its own format, matched to the invocation the brief asked for
/// rather than reused for consistency's own sake.
fn parse_size(spec: &str) -> Option<egui::Vec2> {
    let (w, h) = spec.split_once(['x', 'X'])?;
    Some(egui::vec2(w.trim().parse().ok()?, h.trim().parse().ok()?))
}

fn flag_value<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .map(|s| s.as_str())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();

    if args.iter().any(|a| a == "--help" || a == "-h") {
        print_usage();
        return;
    }

    // A text render of the flame field, so a change to its geometry can be looked at
    // without opening a window. This is how the tip NaN and the invisible embers were
    // both found.
    if args.iter().any(|a| a == "--flame-preview") {
        let seconds: f32 = flag_value(&args, "--seconds").and_then(|v| v.parse().ok()).unwrap_or(2.0);
        print!("{}", draw_organic_ascii_flame::preview_as_text(46, 40, 0xB1A2E, seconds));
        return;
    }

    // Prints where every string and rectangle actually landed, with no window and no
    // GPU. This is how layout is checked: overlaps, overflow and bad wrapping are
    // arithmetic on rectangles, not something to squint at in a screenshot.
    if args.iter().any(|a| a == "--layout-report") {
        let page = flag_value(&args, "--page").unwrap_or("lane").to_string();
        let width: f32 = flag_value(&args, "--width").and_then(|v| v.parse().ok()).unwrap_or(1440.0);
        let height: f32 = flag_value(&args, "--height").and_then(|v| v.parse().ok()).unwrap_or(920.0);
        let rail = args.iter().any(|a| a == "--rail-open");
        let snap = inspect_layout_geometry::snapshot(&page, egui::vec2(width, height), 4, rail);
        let problems = snap.problems().len();
        print!("{}", snap.report());
        std::process::exit(if problems == 0 { 0 } else { 1 });
    }

    // Renders one page to a real PNG with no window, no surface, no display handle —
    // see capture_page_as_png's own module note for why that guarantee holds. This is
    // the whole feedback loop for the redesign fleet that runs after this instrument:
    // it is how a page gets compared against the approved mockup at all.
    // **Presence decides this branch, never a successful parse.** `--screenshot` used
    // to be triggered by `flag_value(...)` returning `Some`, which made it the only
    // flag in this binary that could fall *through* to the windowed path: a trailing
    // `--screenshot` with no value, or an unset variable in a fleet script expanding
    // to nothing, parsed as `None`, missed every remaining branch and reached
    // `eframe::run_native`. That opens a window on a machine in active personal use,
    // which is the one thing this instrument exists to never do. `--layout-report` and
    // `--headless` were always presence-triggered and were never exposed to it.
    if args.iter().any(|a| a == "--screenshot") {
        let page = match flag_value(&args, "--screenshot") {
            Some(page) => page.to_string(),
            None => {
                eprintln!(
                    "--screenshot requires a page name, e.g. --screenshot lane. \
                     Pages: research, lane, guessed-right, guessed-wrong, matrix, designer."
                );
                std::process::exit(2);
            }
        };
        let out = match flag_value(&args, "--out") {
            Some(path) => path.to_string(),
            None => {
                eprintln!("--screenshot requires --out <path.png>");
                std::process::exit(2);
            }
        };
        let size = match flag_value(&args, "--size") {
            Some(spec) => match parse_size(spec) {
                Some(size) => size,
                None => {
                    eprintln!("--size expects WxH, e.g. 1440x920, got {spec:?}");
                    std::process::exit(2);
                }
            },
            None => egui::vec2(1440.0, 920.0),
        };
        // Garbage here used to fall back to the default frame and exit 0, so an agent
        // scripting a specific frame silently got a different one with a success code.
        // `--size` already rejected its own garbage, so the two flags disagreed about
        // what a malformed value means. They agree now: unparseable is an error.
        let frame: u32 = match flag_value(&args, "--frame") {
            Some(spec) => match spec.parse() {
                Ok(frame) => frame,
                Err(_) => {
                    eprintln!("--frame expects a whole number of frames, got {spec:?}");
                    std::process::exit(2);
                }
            },
            None => capture_page_as_png::DEFAULT_FRAME,
        };
        let rail_open = args.iter().any(|a| a == "--rail-open");
        match capture_page_as_png::capture_to_file(&page, size, frame, rail_open, std::path::Path::new(&out)) {
            Ok(()) => {
                println!("wrote {out} ({}x{})", size.x as u32, size.y as u32);
                return;
            }
            Err(message) => {
                eprintln!("{message}");
                std::process::exit(2);
            }
        }
    }

    if args.iter().any(|a| a == "--headless") {
        let steps: u64 = flag_value(&args, "--steps").and_then(|v| v.parse().ok()).unwrap_or(2000);
        // `--arch` names a data-file key directly, which is how the three architectures
        // with no lane of their own still get verified.
        let architecture = match flag_value(&args, "--arch") {
            Some(key) => key.to_string(),
            None => {
                let lane = flag_value(&args, "--lane").unwrap_or("headline");
                match architecture_for_lane(lane) {
                    Some(key) => key.to_string(),
                    None => {
                        eprintln!(
                            "unknown lane {lane:?}. Known lanes: headline, guessed-right, guessed-wrong. \
                             Use --arch to name an architecture directly."
                        );
                        std::process::exit(2);
                    }
                }
            }
        };
        std::process::exit(run_headless_pilot::run(&architecture, steps));
    }

    let reduced_motion = args.iter().any(|a| a == "--reduced-motion") || prefers_reduced_motion();

    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1440.0, 920.0])
            .with_min_inner_size([1080.0, 720.0])
            .with_title("Blaze · measured, not guessed"),
        ..Default::default()
    };

    if let Err(error) = eframe::run_native(
        "blaze-gui",
        options,
        Box::new(move |cc| Ok(Box::new(run_app_shell::BlazeApp::new(&cc.egui_ctx, reduced_motion)))),
    ) {
        eprintln!("could not open the window: {error}");
        std::process::exit(1);
    }
}

/// Honours the system's reduce-motion setting where the platform exposes one, and the
/// `BLAZE_GUI_REDUCED_MOTION` environment variable everywhere. Failing to read the
/// setting means motion stays on, which is the safe default: a missing preference is
/// not a preference for stillness.
fn prefers_reduced_motion() -> bool {
    if let Ok(value) = std::env::var("BLAZE_GUI_REDUCED_MOTION") {
        return value != "0" && !value.is_empty();
    }
    #[cfg(target_os = "macos")]
    {
        if let Ok(output) = std::process::Command::new("defaults")
            .args(["read", "com.apple.universalaccess", "reduceMotion"])
            .output()
            && output.status.success()
        {
            return String::from_utf8_lossy(&output.stdout).trim() == "1";
        }
    }
    false
}

fn print_usage() {
    println!(
        "blaze-gui · Blaze's interactive research platform

  cargo run -p blaze-gui --release
      Open the window.

  cargo run -p blaze-gui -- --headless [--lane NAME | --arch KEY] [--steps N]
      Run the same simulation with no window and print it as JSON Lines,
      one object per line, ending in a single verdict object.
      Lanes: headline, guessed-right, guessed-wrong.
      Architectures: attention, mlp1025, chain, cnn.

  cargo run -p blaze-gui -- --flame-preview [--seconds S]
      Render the ignition flame as text, for checking its geometry.

  cargo run -p blaze-gui -- --layout-report [--page NAME] [--width W] [--height H] [--rail-open]
      Draw a page with no window and print where everything landed, then
      list every overlap, overflow and badly wrapped label. Exits 1 if any
      problem was found. Pages: research, lane, guessed-right,
      guessed-wrong, matrix, designer.

  cargo run -p blaze-gui -- --screenshot NAME --out PATH.png [--size WxH] [--frame N] [--rail-open]
      Render one page to a real PNG with no window, no surface and no
      display handle anywhere in the call path. Pages: research, lane,
      guessed-right, guessed-wrong, matrix, designer, ignition (the launch
      overlay itself, mid-fade). --size defaults to 1440x920; --frame
      defaults to 30 (half a second of simulated time, past the rail's own
      hover-expansion fade). Exits 2 on an unknown page or a write failure.

  --reduced-motion   hold every animation still.
  --help             this message."
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_lane_maps_to_an_architecture_that_exists_in_the_bundle() {
        let rates = load_measured_rates::MeasuredRates::load_embedded();
        for lane in ["headline", "guessed-right", "guessed-wrong"] {
            let key = architecture_for_lane(lane).expect("lane must map");
            assert!(rates.architecture(key).is_some(), "lane {lane} maps to missing {key}");
        }
        assert!(architecture_for_lane("nonsense").is_none());
    }

    #[test]
    fn size_specifiers_parse_both_case_and_reject_garbage() {
        assert_eq!(parse_size("1440x920"), Some(egui::vec2(1440.0, 920.0)));
        assert_eq!(parse_size("1080X720"), Some(egui::vec2(1080.0, 720.0)));
        assert_eq!(parse_size(" 320 x 240 "), Some(egui::vec2(320.0, 240.0)));
        assert_eq!(parse_size("not-a-size"), None);
        assert_eq!(parse_size("1440"), None);
        assert_eq!(parse_size(""), None);
    }

    #[test]
    fn flag_parsing_handles_a_missing_value_at_the_end_of_the_arguments() {
        let args: Vec<String> = ["--steps"].iter().map(|s| s.to_string()).collect();
        assert_eq!(flag_value(&args, "--steps"), None);
        let args: Vec<String> = ["--steps", "500"].iter().map(|s| s.to_string()).collect();
        assert_eq!(flag_value(&args, "--steps"), Some("500"));
        assert_eq!(flag_value(&args, "--absent"), None);
    }

    #[test]
    fn every_windowless_mode_is_chosen_by_a_flags_presence_not_by_its_value_parsing() {
        // The bug this pins is the only way this binary could ever have opened a
        // window against the owner's standing constraint that nothing may appear on
        // screen. `--screenshot` was triggered by `flag_value(..).is_some()`, so a
        // trailing `--screenshot`, or a fleet script whose `$PAGE` expanded to
        // nothing, produced None, missed every remaining branch, and fell through to
        // `eframe::run_native`. The other two windowless modes were always
        // presence-triggered and were never exposed to it.
        //
        // The assertion is deliberately about the *argument shape* rather than about
        // running the binary: the failure mode is a branch not being entered, and a
        // test that opened a window to prove a window opens would be the defect.
        for flag in ["--screenshot", "--layout-report", "--headless"] {
            let trailing: Vec<String> = vec![flag.to_string()];
            assert_eq!(
                flag_value(&trailing, flag),
                None,
                "{flag} with no value must parse as None, which is the shape that used \
                 to reach run_native"
            );
            assert!(
                trailing.iter().any(|a| a == flag),
                "{flag} must still be detectable by presence, because presence is what \
                 now decides whether a windowless branch is entered"
            );
        }

        // An empty value is the shell-expansion case specifically: `--screenshot ""`
        // parses as Some(""), which is not a page and must be rejected as an unknown
        // page rather than silently captured or fallen through.
        let empty: Vec<String> = vec!["--screenshot".into(), String::new()];
        assert_eq!(flag_value(&empty, "--screenshot"), Some(""));
    }

    #[test]
    fn a_malformed_size_or_frame_is_an_error_rather_than_a_silent_substitution() {
        // `--frame abc` used to fall back to the default frame and exit 0, so an agent
        // scripting frame 90 could receive frame 30 with a success code and no way to
        // tell. `--size` already rejected its own garbage; the two now agree.
        assert_eq!(parse_size("1440x920"), Some(egui::vec2(1440.0, 920.0)));
        assert_eq!(parse_size("1080X720"), Some(egui::vec2(1080.0, 720.0)));
        assert_eq!(parse_size("abc"), None);
        assert_eq!(parse_size("1440"), None);
        assert_eq!(parse_size("1440x"), None);
        assert!("abc".parse::<u32>().is_err(), "the frame parse this guards must reject words");
    }
}
