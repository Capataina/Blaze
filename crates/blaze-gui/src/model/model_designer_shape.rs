//! The experiment designer's model: a chosen shape turned into the four rates the race
//! simulator already consumes.
//!
//! **The four parameters are the four rates `RaceModel` reads**, and nothing else in the
//! app has to know this module exists: `stock_full_ms`, `stock_none_ms`,
//! `blaze.sampling_avg_ms` and `blaze.settled_ms`. Everything below derives those four
//! from a shape and hands back a synthetic [`Architecture`], so the designer races on the
//! same arithmetic the headline lane does and draws the same charts.
//!
//! Four derivations feed them, in this order:
//!
//! 1. **Work scale.** An arithmetic cost proxy for the chosen shape against the shape the
//!    architecture was actually measured at. The unfused endpoint is assumed to scale
//!    with it, because an unfused graph is a fixed sequence of kernels whose cost is
//!    dominated by the tensors they touch.
//! 2. **Fusion worth at this shape.** Interpolated between measured points on the one
//!    axis that architecture was swept on, and held at the measured base everywhere else.
//!    This is where the honesty contract bites, and it is the reason for [`Provenance`].
//! 3. **The selection fee**, carried across as the base architecture's own sampling
//!    premium over its settled rate. The fee is a fixed number of sampled steps, so it
//!    scales with step cost on its own once the rates move.
//! 4. **The intermediate advantage**, which applies only at the one shape where an
//!    intermediate plan was actually measured to win. Everywhere else the planner settles
//!    on the better endpoint, which is the conservative reading and the one the crate's
//!    own invariant demands.
//!
//! **What this module refuses to do is as important as what it does.**
//!
//! It does not interpolate the residual MLP across its alignment boundary. The bench
//! folder's conclusion is that the governing variable is divisibility of the matmul inner
//! dimension by the vector width, with four rows in both directions, so widths are
//! interpolated *within* their alignment class and never across it. Averaging 1024 and
//! 1025 would manufacture a value at a width the mechanism says cannot exist.
//!
//! It does not apply that mechanism to attention. The same folder states plainly that
//! alignment explains the MLP and does not explain attention: dim 384 is divisible by
//! 128 and still refuses fusion, and whether the dim-equals-seq coincidence at 256 is the
//! mechanism is recorded as a hypothesis rather than a result. So attention interpolates
//! over its own measured dims and claims no rule at all. Because dim is a whole number
//! and the two measured points either side of the flip are 256 and 257, no interpolated
//! value is ever produced across the discontinuity.
//!
//! It does not estimate outside the measured range. Every parameter carries a range taken
//! from what was actually swept, and the chooser cannot leave it.

use crate::model::load_measured_rates::{Architecture, BlazeProfile, MeasuredRates};

/// Where a figure on the designer came from. The page prints this beside every number,
/// not once at the top, because a page with one banner and twelve numbers invites the
/// reader to forget which of them the banner covered.
#[derive(Debug, Clone, PartialEq)]
pub enum Provenance {
    /// Every parameter is the shape this architecture was measured at, so the rates are
    /// the bundled measurements themselves rather than anything derived.
    Measured,
    /// Something was changed, so the rates are modelled. The variant says where the
    /// fusion-worth figure underneath them came from.
    Estimate(WorthSource),
}

impl Provenance {
    pub fn badge(&self) -> &'static str {
        match self {
            Provenance::Measured => "MEASURED",
            Provenance::Estimate(_) => "ESTIMATE",
        }
    }

    pub fn is_measured(&self) -> bool {
        matches!(self, Provenance::Measured)
    }

    /// The sentence the page prints under the badge.
    pub fn sentence(&self, base_shape: &str) -> String {
        match self {
            Provenance::Measured => format!(
                "These are the measured rates for {base_shape}, replayed rather than modelled. \
                 Every figure on this page is a number the bench actually produced."
            ),
            Provenance::Estimate(source) => format!(
                "This shape was never run. The rates are modelled from {base_shape} by scaling \
                 the unfused cost with the work the shape does, and {}",
                source.sentence()
            ),
        }
    }
}

/// Where the fusion-worth figure behind an estimate came from. The rest of the model is
/// arithmetic; this is the only part carrying a claim about the machine.
#[derive(Debug, Clone, PartialEq)]
pub enum WorthSource {
    /// The chosen value sits exactly on a point the sweep measured, so the worth figure
    /// is measured even though the rates around it are not.
    OnMeasuredPoint { axis: String, value: f64, worth: f64 },
    /// Between two measured points on the swept axis, within one alignment class.
    Interpolated {
        axis: String,
        lower: f64,
        upper: f64,
    },
    /// This architecture was never swept on any shape axis, so the worth is held at the
    /// value measured for its own base shape.
    HeldAtBase { axis_note: &'static str },
}

impl WorthSource {
    pub fn sentence(&self) -> String {
        match self {
            WorthSource::OnMeasuredPoint { axis, value, worth } => format!(
                "taking the fusion worth from the measured {axis} {} cell, which came back at {:+.2}%. \
                 The worth is measured; the rates around it are not.",
                trim_number(*value),
                worth
            ),
            WorthSource::Interpolated { axis, lower, upper } => format!(
                "interpolating the fusion worth between the measured {axis} {} and {axis} {} cells. \
                 Nothing was measured in between.",
                trim_number(*lower),
                trim_number(*upper)
            ),
            WorthSource::HeldAtBase { axis_note } => format!(
                "holding the fusion worth at the value measured for the base shape. {axis_note}"
            ),
        }
    }
}

/// One adjustable dimension of a shape.
#[derive(Debug, Clone)]
pub struct ParameterSpec {
    pub key: &'static str,
    pub label: &'static str,
    pub base: f64,
    pub min: f64,
    pub max: f64,
    /// The increment the plus and minus controls move by.
    pub step: f64,
    /// Values on this axis that the sweep actually measured, offered as one-press jumps.
    /// Empty for an axis nothing was swept on.
    pub measured_points: &'static [f64],
    /// Whether this axis is the one the architecture's fusion worth is modelled along.
    pub is_swept_axis: bool,
    /// One line saying what moving this does, shown on hover.
    pub hint: &'static str,
}

/// The chosen shape: one value per parameter, in the spec's own order.
#[derive(Debug, Clone, PartialEq)]
pub struct ChosenShape {
    pub architecture: String,
    pub values: Vec<f64>,
}

impl ChosenShape {
    pub fn base_for(architecture: &str) -> Self {
        ChosenShape {
            architecture: architecture.to_string(),
            values: parameters(architecture).iter().map(|p| p.base).collect(),
        }
    }

    pub fn value(&self, key: &str) -> f64 {
        parameters(&self.architecture)
            .iter()
            .position(|p| p.key == key)
            .and_then(|i| self.values.get(i).copied())
            .unwrap_or_default()
    }

    /// The shape as the page prints it, in the same separator style as the bundled
    /// measurements' own shape strings.
    pub fn describe(&self) -> String {
        let specs = parameters(&self.architecture);
        let parts: Vec<String> = specs
            .iter()
            .zip(&self.values)
            .map(|(spec, value)| format!("{} {}", spec.label, trim_number(*value)))
            .collect();
        parts.join(" \u{b7} ")
    }

    fn is_base(&self) -> bool {
        parameters(&self.architecture)
            .iter()
            .zip(&self.values)
            .all(|(spec, value)| (spec.base - value).abs() < f64::EPSILON)
    }
}

/// The adjustable parameters for an architecture, in display order.
///
/// Every range is the range that was actually swept, or a range around the base within
/// which the work proxy is credible. The chooser cannot leave it, because an estimate
/// outside the measured range is not an estimate, it is a guess with a badge on it.
pub fn parameters(architecture: &str) -> &'static [ParameterSpec] {
    match architecture {
        "attention" => &ATTENTION_PARAMETERS,
        "mlp1025" => &MLP_PARAMETERS,
        "chain" => &CHAIN_PARAMETERS,
        "cnn" => &CNN_PARAMETERS,
        _ => &[],
    }
}

static ATTENTION_PARAMETERS: [ParameterSpec; 4] = [
    ParameterSpec {
        key: "batch",
        label: "batch",
        base: 8.0,
        min: 1.0,
        max: 64.0,
        step: 1.0,
        measured_points: &[8.0],
        is_swept_axis: false,
        hint: "How many sequences the step processes at once. Work scales with it directly.",
    },
    ParameterSpec {
        key: "seq",
        label: "seq",
        base: 256.0,
        min: 64.0,
        max: 512.0,
        step: 32.0,
        measured_points: &[256.0],
        is_swept_axis: false,
        hint: "Sequence length. The attention matrix is square in this, so work grows with its square.",
    },
    ParameterSpec {
        key: "dim",
        label: "dim",
        base: 256.0,
        min: 256.0,
        max: 384.0,
        step: 1.0,
        measured_points: &[256.0, 257.0, 258.0, 384.0],
        is_swept_axis: true,
        hint: "The axis attention was swept on, and the one that changes its category. \
               Adding one to 256 flips it from wanting fusion to refusing it.",
    },
    ParameterSpec {
        key: "depth",
        label: "depth",
        base: 4.0,
        min: 1.0,
        max: 12.0,
        step: 1.0,
        measured_points: &[4.0],
        is_swept_axis: false,
        hint: "How many attention blocks are stacked. Work scales with it directly.",
    },
];

static MLP_PARAMETERS: [ParameterSpec; 3] = [
    ParameterSpec {
        key: "batch",
        label: "batch",
        base: 256.0,
        min: 64.0,
        max: 1024.0,
        step: 64.0,
        measured_points: &[256.0],
        is_swept_axis: false,
        hint: "Rows per step. Work scales with it directly.",
    },
    ParameterSpec {
        key: "width",
        label: "width",
        base: 1025.0,
        min: 1000.0,
        max: 2100.0,
        step: 1.0,
        measured_points: &[1024.0, 1025.0, 1026.0, 1032.0, 2049.0],
        is_swept_axis: true,
        hint: "The matmul's inner dimension, and the axis this architecture flips on. \
               Divisible by eight and it wants fusion; not divisible and it does not.",
    },
    ParameterSpec {
        key: "depth",
        label: "depth",
        base: 8.0,
        min: 2.0,
        max: 16.0,
        step: 1.0,
        measured_points: &[8.0],
        is_swept_axis: false,
        hint: "How many residual blocks are stacked.",
    },
];

static CHAIN_PARAMETERS: [ParameterSpec; 3] = [
    ParameterSpec {
        key: "batch",
        label: "batch",
        base: 512.0,
        min: 128.0,
        max: 2048.0,
        step: 128.0,
        measured_points: &[512.0, 1024.0, 2048.0],
        is_swept_axis: true,
        hint: "The axis the chain was swept on. Fusion gets more valuable as the batch grows, \
               monotonically, from about twelve hundred per cent to about three thousand seven hundred.",
    },
    ParameterSpec {
        key: "width",
        label: "width",
        base: 4096.0,
        min: 1024.0,
        max: 8192.0,
        step: 512.0,
        measured_points: &[4096.0],
        is_swept_axis: false,
        hint: "Elements per row. The chain is memory bound, so work scales with it directly.",
    },
    ParameterSpec {
        key: "depth",
        label: "depth",
        base: 48.0,
        min: 8.0,
        max: 64.0,
        step: 4.0,
        measured_points: &[48.0],
        is_swept_axis: false,
        hint: "How many elementwise operations are chained. This is what makes fusion enormous here.",
    },
];

static CNN_PARAMETERS: [ParameterSpec; 4] = [
    ParameterSpec {
        key: "batch",
        label: "batch",
        base: 64.0,
        min: 16.0,
        max: 256.0,
        step: 16.0,
        measured_points: &[64.0],
        is_swept_axis: false,
        hint: "Images per step.",
    },
    ParameterSpec {
        key: "size",
        label: "size",
        base: 64.0,
        min: 32.0,
        max: 128.0,
        step: 8.0,
        measured_points: &[64.0],
        is_swept_axis: false,
        hint: "Spatial edge length. Work grows with its square.",
    },
    ParameterSpec {
        key: "channels",
        label: "channels",
        base: 32.0,
        min: 8.0,
        max: 64.0,
        step: 8.0,
        measured_points: &[32.0],
        is_swept_axis: false,
        hint: "Feature maps per layer. A convolution's work grows with its square.",
    },
    ParameterSpec {
        key: "depth",
        label: "depth",
        base: 3.0,
        min: 1.0,
        max: 8.0,
        step: 1.0,
        measured_points: &[3.0],
        is_swept_axis: false,
        hint: "How many convolution blocks are stacked.",
    },
];

/// Parameter 1: the arithmetic cost proxy, relative to the measured base shape.
fn work_scale(shape: &ChosenShape) -> f64 {
    let v = |key: &str| shape.value(key);
    let specs = parameters(&shape.architecture);
    let base = |key: &str| {
        specs
            .iter()
            .find(|s| s.key == key)
            .map(|s| s.base)
            .unwrap_or(1.0)
    };
    let work = match shape.architecture.as_str() {
        // Two matmuls sandwiching a softmax: one square in the sequence, one square in
        // the model dimension.
        "attention" => {
            let f = |b: f64, s: f64, d: f64, depth: f64| b * depth * (s * s * d + s * d * d);
            f(v("batch"), v("seq"), v("dim"), v("depth"))
                / f(base("batch"), base("seq"), base("dim"), base("depth"))
        }
        // Matmul dominated, so the width enters squared.
        "mlp1025" => {
            let f = |b: f64, w: f64, d: f64| b * d * w * w;
            f(v("batch"), v("width"), v("depth")) / f(base("batch"), base("width"), base("depth"))
        }
        // Memory bound elementwise work: linear in every dimension.
        "chain" => {
            let f = |b: f64, w: f64, d: f64| b * d * w;
            f(v("batch"), v("width"), v("depth")) / f(base("batch"), base("width"), base("depth"))
        }
        // A convolution's work grows with the spatial area and with the square of the
        // channel count.
        "cnn" => {
            let f = |b: f64, s: f64, c: f64, d: f64| b * d * s * s * c * c;
            f(v("batch"), v("size"), v("channels"), v("depth"))
                / f(base("batch"), base("size"), base("channels"), base("depth"))
        }
        _ => 1.0,
    };
    work.max(1e-6)
}

/// Parameter 2: what fusion is worth at this shape, and where that figure came from.
///
/// The measured points are transcribed from the bench folder's own tables. They are
/// written here rather than read from `classification_matrix.json` deliberately: the
/// snapshot is a document the matrix page renders, and a model silently changing its
/// arithmetic because a document gained a row is a worse failure than a duplicated
/// number. The test below pins the two against each other, so drift is caught rather
/// than absorbed.
fn fusion_worth(shape: &ChosenShape, base_worth: f64) -> (f64, WorthSource) {
    match shape.architecture.as_str() {
        "attention" => {
            let points: &[(f64, f64)] = &[
                (256.0, 3.90),
                (257.0, -28.81),
                (258.0, -16.51),
                (384.0, -7.97),
            ];
            interpolate("dim", shape.value("dim"), points)
        }
        "mlp1025" => {
            let width = shape.value("width");
            // Within the alignment class, never across it. Divisibility of the matmul
            // inner dimension by the vector width is what the bench folder concluded
            // governs this architecture, on four rows in both directions.
            if width % 8.0 == 0.0 {
                interpolate("aligned width", width, &[(1024.0, 6.67), (1032.0, 3.61)])
            } else {
                interpolate(
                    "unaligned width",
                    width,
                    &[(1025.0, -15.51), (1026.0, -2.87), (2049.0, -5.00)],
                )
            }
        }
        "chain" => {
            let points: &[(f64, f64)] = &[(512.0, 1197.56), (1024.0, 2359.92), (2048.0, 3733.12)];
            interpolate("batch", shape.value("batch"), points)
        }
        _ => (
            base_worth,
            WorthSource::HeldAtBase {
                axis_note: "This architecture was never swept on a shape axis, so nothing here \
                            claims its category would change.",
            },
        ),
    }
}

/// Piecewise-linear over measured points, clamped at both ends.
///
/// A value landing exactly on a measured point reports itself as measured, which is what
/// makes the designer's own presets meaningful: pressing the chip for width 1024 gives a
/// worth figure the bench really produced.
fn interpolate(axis: &str, value: f64, points: &[(f64, f64)]) -> (f64, WorthSource) {
    if let Some((at, worth)) = points.iter().find(|(at, _)| (*at - value).abs() < 1e-9) {
        return (
            *worth,
            WorthSource::OnMeasuredPoint {
                axis: axis.to_string(),
                value: *at,
                worth: *worth,
            },
        );
    }
    let first = points[0];
    let last = points[points.len() - 1];
    if value <= first.0 {
        return (
            first.1,
            WorthSource::OnMeasuredPoint {
                axis: axis.to_string(),
                value: first.0,
                worth: first.1,
            },
        );
    }
    if value >= last.0 {
        return (
            last.1,
            WorthSource::OnMeasuredPoint {
                axis: axis.to_string(),
                value: last.0,
                worth: last.1,
            },
        );
    }
    for pair in points.windows(2) {
        let (lower, lower_worth) = pair[0];
        let (upper, upper_worth) = pair[1];
        if value > lower && value < upper {
            let t = (value - lower) / (upper - lower);
            return (
                lower_worth + (upper_worth - lower_worth) * t,
                WorthSource::Interpolated {
                    axis: axis.to_string(),
                    lower,
                    upper,
                },
            );
        }
    }
    (
        last.1,
        WorthSource::OnMeasuredPoint {
            axis: axis.to_string(),
            value: last.0,
            worth: last.1,
        },
    )
}

/// What the designer hands to the race.
#[derive(Debug, Clone)]
pub struct DesignedExperiment {
    pub architecture: Architecture,
    pub provenance: Provenance,
    pub work_scale: f64,
    pub fusion_worth_pct: f64,
    pub base_shape: String,
    pub shape: ChosenShape,
}

impl DesignedExperiment {
    /// The plan the modelled planner would settle on, in words.
    pub fn decision(&self) -> &str {
        &self.architecture.blaze.decision
    }
}

/// Builds the synthetic architecture the race runs on.
///
/// **At the base shape this returns the bundled measurements unchanged**, which is what
/// lets the MEASURED badge mean something: the reader can check that switching a
/// parameter away and back returns to the numbers the landing page quotes.
pub fn design(rates: &MeasuredRates, shape: &ChosenShape) -> Option<DesignedExperiment> {
    let base = rates.architecture(&shape.architecture)?;

    // At the base shape the designer replays rather than models. Running the shape
    // through the derivation would produce numbers close to the measurements and not
    // equal to them, because the fusion-worth figure the sweep recorded for a shape and
    // the one the branch-2 rates were taken under are two different measurements of the
    // same machine. Close is not the contract: the MEASURED badge claims these are the
    // bundled numbers, so at the base shape they are the bundled numbers.
    if shape.is_base() {
        let mut architecture = base.clone();
        architecture.shape = shape.describe();
        return Some(DesignedExperiment {
            architecture,
            provenance: Provenance::Measured,
            work_scale: 1.0,
            fusion_worth_pct: base.fusion_worth_pct,
            base_shape: base.shape.clone(),
            shape: shape.clone(),
        });
    }

    let scale = work_scale(shape);
    let (worth, source) = fusion_worth(shape, base.fusion_worth_pct);

    // The unfused endpoint is the compute the graph does regardless of plan, so it
    // carries the work scale directly. The fused endpoint is that, divided by whatever
    // fusion is worth at this shape, arranged so the base shape reproduces the file.
    let stock_none_ms = base.stock_none_ms * scale;
    let stock_full_ms =
        base.stock_full_ms * scale * (1.0 + base.fusion_worth_pct / 100.0) / (1.0 + worth / 100.0);

    let measured = false;
    let best_stock = stock_full_ms.min(stock_none_ms);
    // Parameter 4: the intermediate advantage is a measured property of exactly one
    // shape. Away from it the planner settles on the better endpoint, which is the
    // conservative reading and keeps the crate's own invariant true by construction.
    let settled_ms = if measured {
        base.blaze.settled_ms
    } else {
        best_stock
    };
    // Parameter 3: the fee, as the base architecture's own sampling premium over its
    // settled rate. Step counts carry across unchanged, so the fee in seconds scales
    // with the step cost on its own.
    let premium = if base.blaze.settled_ms > 0.0 {
        base.blaze.sampling_avg_ms / base.blaze.settled_ms
    } else {
        1.0
    };
    let sampling_avg_ms = settled_ms * premium;

    let decision = if measured {
        base.blaze.decision.clone()
    } else if stock_none_ms < stock_full_ms {
        "no fusion".to_string()
    } else {
        "kept full fusion".to_string()
    };

    let architecture = Architecture {
        key: base.key.clone(),
        label: base.label.clone(),
        shape: shape.describe(),
        op_count: base.op_count,
        stock_full_ms,
        stock_none_ms,
        fusion_worth_pct: worth,
        headline_pct: base.headline_pct,
        headline_verdict: base.headline_verdict.clone(),
        headline_tone: base.headline_tone.clone(),
        noise_band_pct: base.noise_band_pct.clone(),
        blaze: BlazeProfile {
            warm_end_step: base.blaze.warm_end_step,
            settle_step: base.blaze.settle_step,
            sampling_avg_ms,
            settled_ms,
            decision,
            winning_cut_label: if measured {
                base.blaze.winning_cut_label.clone()
            } else {
                "modelled from the better endpoint".to_string()
            },
            winning_cuts: if measured {
                base.blaze.winning_cuts.clone()
            } else {
                Vec::new()
            },
        },
    };

    Some(DesignedExperiment {
        architecture,
        provenance: if measured {
            Provenance::Measured
        } else {
            Provenance::Estimate(source)
        },
        work_scale: scale,
        fusion_worth_pct: worth,
        base_shape: base.shape.clone(),
        shape: shape.clone(),
    })
}

/// Drops a trailing `.0` so a whole number reads as one.
pub fn trim_number(value: f64) -> String {
    if (value - value.round()).abs() < 1e-9 {
        format!("{}", value.round() as i64)
    } else {
        format!("{value:.2}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rates() -> MeasuredRates {
        MeasuredRates::load_embedded()
    }

    /// Every bundled architecture is designable, and its base shape's parameters agree
    /// with the shape string the measurements file itself carries. That agreement is the
    /// only thing stopping this module's hardcoded base values drifting away from the
    /// data they claim to describe.
    #[test]
    fn every_bundled_architecture_has_parameters_that_match_its_measured_shape() {
        let rates = rates();
        for arch in &rates.architectures {
            let specs = parameters(&arch.key);
            assert!(!specs.is_empty(), "{} has no parameters", arch.key);
            for spec in specs {
                assert!(spec.min <= spec.base && spec.base <= spec.max, "{} {} base is outside its own range", arch.key, spec.key);
                assert!(spec.step > 0.0);
                assert!(
                    spec.measured_points.contains(&spec.base),
                    "{} {} does not list its own base as a measured point",
                    arch.key,
                    spec.key
                );
                // The dimensions this module hardcodes must agree with the shape string
                // the data file wrote independently of it. Only the labels that file
                // actually names are checkable: its attention string carries no depth
                // and its CNN string carries no size, and inventing agreement for the
                // two it omits would make the check weaker rather than stricter.
                if arch.shape.contains(spec.label) {
                    assert!(
                        arch.shape.contains(&trim_number(spec.base)),
                        "{} shape {:?} names {} and disagrees with this module's base of {}",
                        arch.key,
                        arch.shape,
                        spec.label,
                        trim_number(spec.base)
                    );
                }
            }
            assert!(
                specs.iter().filter(|s| s.is_swept_axis).count() <= 1,
                "{} claims more than one swept axis",
                arch.key
            );
        }
    }

    /// The base shape returns the bundled measurements untouched. Without this the
    /// MEASURED badge would be a decoration rather than a claim.
    #[test]
    fn the_base_shape_reproduces_the_bundled_rates_exactly() {
        let rates = rates();
        for arch in &rates.architectures {
            let shape = ChosenShape::base_for(&arch.key);
            let designed = design(&rates, &shape).expect("a bundled architecture designs");
            assert_eq!(designed.provenance, Provenance::Measured, "{}", arch.key);
            let built = &designed.architecture;
            assert!((built.stock_full_ms - arch.stock_full_ms).abs() < 1e-9, "{}", arch.key);
            assert!((built.stock_none_ms - arch.stock_none_ms).abs() < 1e-9, "{}", arch.key);
            assert!((built.blaze.settled_ms - arch.blaze.settled_ms).abs() < 1e-9, "{}", arch.key);
            assert!((built.blaze.sampling_avg_ms - arch.blaze.sampling_avg_ms).abs() < 1e-6, "{}", arch.key);
            assert_eq!(built.blaze.decision, arch.blaze.decision, "{}", arch.key);
        }
    }

    /// One step off the base is an estimate, in every direction, on every parameter.
    #[test]
    fn one_step_away_from_the_base_is_an_estimate() {
        let rates = rates();
        for arch in &rates.architectures {
            let specs = parameters(&arch.key);
            for (index, spec) in specs.iter().enumerate() {
                for direction in [-1.0, 1.0] {
                    let moved = spec.base + spec.step * direction;
                    if moved < spec.min || moved > spec.max {
                        continue;
                    }
                    let mut shape = ChosenShape::base_for(&arch.key);
                    shape.values[index] = moved;
                    let designed = design(&rates, &shape).unwrap();
                    assert!(
                        !designed.provenance.is_measured(),
                        "{} at {} {} claimed to be measured",
                        arch.key,
                        spec.key,
                        moved
                    );
                    assert_eq!(designed.provenance.badge(), "ESTIMATE");
                }
            }
        }
    }

    /// Moving a parameter away and back returns to the measured rates. A model that
    /// drifted on a round trip would make the badge unreadable.
    #[test]
    fn a_round_trip_returns_to_the_measured_rates() {
        let rates = rates();
        let mut shape = ChosenShape::base_for("attention");
        let before = design(&rates, &shape).unwrap().architecture.stock_full_ms;
        shape.values[0] = 16.0;
        assert!(!design(&rates, &shape).unwrap().provenance.is_measured());
        shape.values[0] = 8.0;
        let after = design(&rates, &shape).unwrap();
        assert!(after.provenance.is_measured());
        assert!((after.architecture.stock_full_ms - before).abs() < 1e-9);
    }

    /// The residual MLP's alignment flip is the designer's headline demonstration, so
    /// it is pinned: one added to an aligned width has to reverse the verdict.
    #[test]
    fn adding_one_to_an_aligned_width_flips_the_mlp_out_of_fusion() {
        let rates = rates();
        let mut shape = ChosenShape::base_for("mlp1025");
        let width = parameters("mlp1025").iter().position(|p| p.key == "width").unwrap();

        shape.values[width] = 1024.0;
        let aligned = design(&rates, &shape).unwrap();
        assert!(aligned.fusion_worth_pct > 0.0, "1024 should want fusion");
        assert_eq!(aligned.architecture.blaze.decision, "kept full fusion");

        shape.values[width] = 1025.0;
        let unaligned = design(&rates, &shape).unwrap();
        assert!(unaligned.fusion_worth_pct < 0.0, "1025 should refuse fusion");
        assert_eq!(unaligned.architecture.blaze.decision, "no fusion");
    }

    /// The interpolation never crosses the alignment boundary. 1028 is unaligned and
    /// must be modelled from unaligned measurements, not from an average of 1026 and
    /// 1032 that would put it back into fusion.
    #[test]
    fn an_unaligned_width_is_never_interpolated_from_aligned_measurements() {
        let rates = rates();
        let mut shape = ChosenShape::base_for("mlp1025");
        let width = parameters("mlp1025").iter().position(|p| p.key == "width").unwrap();
        for candidate in [1027.0, 1028.0, 1029.0, 1030.0, 1031.0] {
            shape.values[width] = candidate;
            let designed = design(&rates, &shape).unwrap();
            assert!(
                designed.fusion_worth_pct < 0.0,
                "width {candidate} is not divisible by eight and must not want fusion"
            );
            match &designed.provenance {
                Provenance::Estimate(WorthSource::Interpolated { axis, .. }) => {
                    assert_eq!(axis, "unaligned width")
                }
                other => panic!("width {candidate} took the wrong source: {other:?}"),
            }
        }
    }

    /// Attention's discontinuity sits between two adjacent whole numbers, so no whole
    /// dim can ever land inside it. That is what makes interpolating this axis honest
    /// despite the flip.
    #[test]
    fn no_whole_dim_is_ever_interpolated_across_attentions_flip() {
        let rates = rates();
        let mut shape = ChosenShape::base_for("attention");
        let dim = parameters("attention").iter().position(|p| p.key == "dim").unwrap();
        for candidate in 256..=384 {
            shape.values[dim] = candidate as f64;
            let designed = design(&rates, &shape).unwrap();
            if candidate == 256 {
                assert!(designed.fusion_worth_pct > 0.0);
            } else {
                assert!(
                    designed.fusion_worth_pct < 0.0,
                    "dim {candidate} claims fusion pays, which no attention measurement supports"
                );
            }
        }
    }

    /// The crate's own invariant, enforced on every shape the designer can reach rather
    /// than only on the bundled four: Blaze's settled rate can never be worse than the
    /// best stock rate, because the framework's plan is always a candidate.
    #[test]
    fn no_reachable_shape_makes_blaze_slower_than_the_best_stock_arm() {
        let rates = rates();
        for arch in &rates.architectures {
            let specs = parameters(&arch.key);
            for (index, spec) in specs.iter().enumerate() {
                let mut value = spec.min;
                while value <= spec.max {
                    let mut shape = ChosenShape::base_for(&arch.key);
                    shape.values[index] = value;
                    let built = design(&rates, &shape).unwrap().architecture;
                    let best = built.stock_full_ms.min(built.stock_none_ms);
                    assert!(
                        built.blaze.settled_ms <= best + 1e-9,
                        "{} at {} {} settles at {} against a best stock of {}",
                        arch.key,
                        spec.key,
                        value,
                        built.blaze.settled_ms,
                        best
                    );
                    assert!(built.stock_full_ms > 0.0 && built.stock_none_ms > 0.0);
                    value += spec.step;
                }
            }
        }
    }

    /// Work scale is monotonic in every parameter, in the direction the proxy claims.
    #[test]
    fn more_work_always_costs_more_time() {
        let rates = rates();
        for arch in &rates.architectures {
            for (index, spec) in parameters(&arch.key).iter().enumerate() {
                let mut small = ChosenShape::base_for(&arch.key);
                small.values[index] = spec.min;
                let mut large = ChosenShape::base_for(&arch.key);
                large.values[index] = spec.max;
                if spec.min == spec.max {
                    continue;
                }
                let small_none = design(&rates, &small).unwrap().architecture.stock_none_ms;
                let large_none = design(&rates, &large).unwrap().architecture.stock_none_ms;
                assert!(
                    large_none > small_none,
                    "{} {} does not cost more at {} than at {}",
                    arch.key,
                    spec.key,
                    spec.max,
                    spec.min
                );
            }
        }
    }

    /// The model's own measured points must agree with the snapshot the matrix page
    /// draws. They are two copies of the same figures and this is what stops them
    /// drifting apart in silence.
    #[test]
    fn the_models_measured_points_agree_with_the_classification_snapshot() {
        use crate::model::load_classification_matrix::ClassificationMatrix;
        let matrix = ClassificationMatrix::load_embedded();
        let worth_of = |arch: &str, shape: &str| -> f64 {
            matrix
                .rows
                .iter()
                .find(|r| r.architecture == arch && r.shape == shape)
                .and_then(|r| r.fusion_worth_pct)
                .unwrap_or_else(|| panic!("{arch} at {shape} is missing from the snapshot"))
        };
        assert!((worth_of("mlp", "width 1024") - 6.67).abs() < 1e-9);
        assert!((worth_of("mlp", "width 1025") + 15.51).abs() < 1e-9);
        assert!((worth_of("mlp", "width 1032") - 3.61).abs() < 1e-9);
        assert!((worth_of("attention", "dim 256") - 3.90).abs() < 1e-9);
        assert!((worth_of("attention", "dim 258") + 16.51).abs() < 1e-9);
        assert!((worth_of("attention", "dim 384") + 7.97).abs() < 1e-9);
        assert!((worth_of("chain", "b1024 w4096 d48") - 2359.92).abs() < 1e-9);
        assert!((worth_of("chain", "b2048 w4096 d48") - 3733.12).abs() < 1e-9);
    }

    #[test]
    fn a_measured_point_reports_itself_as_measured_even_when_the_rates_are_not() {
        let rates = rates();
        let mut shape = ChosenShape::base_for("mlp1025");
        let width = parameters("mlp1025").iter().position(|p| p.key == "width").unwrap();
        shape.values[width] = 1032.0;
        let designed = design(&rates, &shape).unwrap();
        assert!(!designed.provenance.is_measured());
        match &designed.provenance {
            Provenance::Estimate(WorthSource::OnMeasuredPoint { value, .. }) => {
                assert_eq!(*value, 1032.0)
            }
            other => panic!("expected a measured point, got {other:?}"),
        }
        assert!(designed.provenance.sentence("x").contains("measured"));
    }

    #[test]
    fn an_architecture_with_no_swept_axis_says_so_rather_than_inventing_one() {
        let rates = rates();
        let mut shape = ChosenShape::base_for("cnn");
        shape.values[0] = 128.0;
        let designed = design(&rates, &shape).unwrap();
        match &designed.provenance {
            Provenance::Estimate(WorthSource::HeldAtBase { .. }) => {}
            other => panic!("the CNN invented a swept axis: {other:?}"),
        }
        assert!((designed.fusion_worth_pct - 141.0).abs() < 1e-9);
    }

    #[test]
    fn no_copy_in_this_module_uses_an_em_dash() {
        let rates = rates();
        let mut shape = ChosenShape::base_for("attention");
        shape.values[0] = 16.0;
        let designed = design(&rates, &shape).unwrap();
        assert!(!designed.provenance.sentence(&designed.base_shape).contains('\u{2014}'));
        for spec in parameters("attention") {
            assert!(!spec.hint.contains('\u{2014}'));
        }
    }

    #[test]
    fn a_shape_describes_itself_in_the_files_own_separator_style() {
        let shape = ChosenShape::base_for("attention");
        assert_eq!(shape.describe(), "batch 8 \u{b7} seq 256 \u{b7} dim 256 \u{b7} depth 4");
    }
}
