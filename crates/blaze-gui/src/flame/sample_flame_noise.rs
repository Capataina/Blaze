//! The hash and value noise the flame engine is built on, reproduced from
//! `design/flame/flame-lab.html` exactly rather than approximately.
//!
//! **Why exactly.** Every non-deterministic-looking thing in the flame comes out of
//! these two functions: the eigen coefficients' slow walk, the jump decisions, the
//! fast turbulence that boils the rim, and the per-cell glyph dither. Substituting a
//! different-but-equally-good hash would give a different-but-equally-good flame,
//! which is not the one that was approved after eleven rounds. So this is a
//! transcription, and the tests pin it to values read out of the lab page in node.
//!
//! **The one subtlety.** The lab's hash multiplies an i32 by 1274126177 in
//! JavaScript, where every number is an f64. That product reaches about 2^61, past
//! the 2^53 an f64 holds exactly, so the low bits are *lost to rounding* before the
//! result is truncated back to i32. That rounding is part of the function. Doing the
//! multiply in i64 or with wrapping i32 arithmetic would be more correct and would
//! produce a different flame, so the multiply happens in f64 here too.

/// JavaScript's `ToInt32`: truncate toward zero, take the low 32 bits, interpret as
/// signed. This is what `|0` does, and what `>>` implicitly does to its operand.
fn to_int32(v: f64) -> i32 {
    let wrapped = v.trunc().rem_euclid(4_294_967_296.0);
    if wrapped >= 2_147_483_648.0 {
        (wrapped - 4_294_967_296.0) as i32
    } else {
        wrapped as i32
    }
}

/// Three integers to a value in `[0, 1)`, quantised to thousandths.
///
/// The arguments are `f64` rather than integers because the callers pass things like
/// `(t * 17.0).trunc()`, which outgrows `i32` on a long-running window; taking them
/// as floats and wrapping here is what the lab does.
pub fn hash_unit(x: f64, y: f64, seed: f64) -> f32 {
    let mixed = to_int32(x * 374_761_393.0 + y * 668_265_263.0 + seed * 1_442_695_041.0);
    // The f64 multiply, and its rounding, are deliberate. See the module note.
    let scrambled = to_int32(f64::from(mixed ^ (mixed >> 13)) * 1_274_126_177.0);
    let folded = (scrambled ^ (scrambled >> 16)) as u32;
    (folded % 1000) as f32 / 1000.0
}

/// Two-dimensional value noise in `[0, 1)`, smoothstep-interpolated between lattice
/// points so the field undulates instead of stepping.
pub fn value_noise(x: f64, y: f64, seed: f64) -> f32 {
    let (xi, yi) = (x.floor(), y.floor());
    let (xf, yf) = ((x - xi) as f32, (y - yi) as f32);
    let u = xf * xf * (3.0 - 2.0 * xf);
    let v = yf * yf * (3.0 - 2.0 * yf);
    hash_unit(xi, yi, seed) * (1.0 - u) * (1.0 - v)
        + hash_unit(xi + 1.0, yi, seed) * u * (1.0 - v)
        + hash_unit(xi, yi + 1.0, seed) * (1.0 - u) * v
        + hash_unit(xi + 1.0, yi + 1.0, seed) * u * v
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_hash_matches_the_lab_page_probe_for_probe() {
        // Read out of design/flame/flame-lab.html's own `hash` in node, which is the
        // only way to know the f64 rounding was reproduced rather than approximated.
        // A wrapping-i32 multiply passes none of these.
        for (x, y, s, want) in [
            (0.0, 0.0, 7.0, 0.540),
            (1.0, 2.0, 3.0, 0.624),
            (-5.0, 7.0, 201.0, 0.337),
            (1_000_000.0, 3.0, 9.0, 0.102),
        ] {
            let got = hash_unit(x, y, s);
            assert!(
                (got - want).abs() < 1e-6,
                "hash_unit({x}, {y}, {s}) was {got}, the lab says {want}"
            );
        }
    }

    #[test]
    fn the_hash_stays_inside_the_unit_interval_across_a_wide_argument_sweep() {
        // Including arguments past i32, which a long-running window reaches: the
        // flame's turbulence hashes `(t * 17).trunc()`, and t counts seconds forever.
        for i in -400..400 {
            for s in [0.0, 5.0, 201.0, 207.0] {
                let v = hash_unit(f64::from(i) * 9_000_000.0, f64::from(i), s);
                assert!((0.0..1.0).contains(&v), "hash_unit escaped the unit interval: {v}");
            }
        }
    }

    #[test]
    fn value_noise_is_continuous_across_a_lattice_boundary() {
        // The property the smoothstep buys: crossing an integer must not step. If it
        // did, the boil would flicker in columns rather than flow.
        let left = value_noise(3.0 - 1e-4, 2.37, 11.0);
        let right = value_noise(3.0 + 1e-4, 2.37, 11.0);
        assert!(
            (left - right).abs() < 1e-3,
            "value noise jumped across x = 3: {left} then {right}"
        );
    }

    #[test]
    fn value_noise_hits_the_lattice_hash_exactly_at_lattice_points() {
        for (x, y) in [(0.0, 0.0), (4.0, 9.0), (-3.0, 2.0)] {
            assert!((value_noise(x, y, 5.0) - hash_unit(x, y, 5.0)).abs() < 1e-6);
        }
    }
}
