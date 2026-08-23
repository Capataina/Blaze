//! The measurement protocol — how a single timing sample is taken.
//!
//! This is the one part of the v1 rig that is deliberately **not** throwaway.
//! The rig around it will be rewritten several times; numbers taken under a
//! different protocol cannot be compared with numbers taken under this one, so
//! the protocol has to stay still even while everything else moves.
//!
//! Three rules it exists to enforce. Each one, when skipped, produces a
//! confident number rather than an obvious failure, which is what makes them
//! worth encoding rather than remembering:
//!
//! 1. **Synchronise before stopping the clock.** Burn's fusion backend buffers
//!    operations in order to build its optimisations, and GPU execution is
//!    asynchronous on top of that. Timing without `flush` then `sync` measures
//!    how fast Rust can enqueue work — roughly a thousand times faster than
//!    the work itself, and completely meaningless.
//! 2. **Warm up.** The first iterations pay kernel compilation and autotune
//!    cache fill, both enormous next to a steady-state pass.
//! 3. **Never let observation into the timed region.** Measured on this rig:
//!    turning Burn's fusion logger on to stdout moved the median from 0.4886
//!    to 0.6828 ms and took the noise band from 8.5% to 22.5%. Plan readback
//!    and timing are therefore separate runs, never one run doing both.

use crate::summarise_timing_samples::TimingSamples;
use burn::prelude::*;
use std::time::{Duration, Instant};

/// Run `f` once and block until the device has genuinely finished.
///
/// Both calls are load-bearing and neither is sufficient alone. `flush` pushes
/// Burn's buffered fusion queue out for execution; `sync` waits for the GPU to
/// finish it. Without `flush` the work may still be sitting in the fusion
/// buffer when the clock stops; without `sync` it may be in flight on the GPU.
#[inline]
pub fn time_one_iteration<F: FnMut()>(device: &Device, f: &mut F) -> Duration {
    let start = Instant::now();
    f();
    device.flush();
    device
        .sync()
        .expect("device sync failed — this makes the measurement invalid, not slow");
    start.elapsed()
}

/// Discard iterations until kernel compilation and autotune cache fill are paid.
pub fn run_warmup_iterations<F: FnMut()>(device: &Device, iterations: usize, f: &mut F) {
    for _ in 0..iterations {
        let _ = time_one_iteration(device, f);
    }
}

/// Collect `iterations` timed samples of one configuration.
pub fn collect_timing_samples<F: FnMut()>(
    device: &Device,
    label: &str,
    iterations: usize,
    f: &mut F,
) -> TimingSamples {
    let mut durations = Vec::with_capacity(iterations);
    for _ in 0..iterations {
        durations.push(time_one_iteration(device, f));
    }
    TimingSamples::new(label, durations)
}

/// Interleave several configurations round-robin, rotating the order each round.
///
/// The single most important function here for validity. Measuring `A x100`
/// then `B x100` on a laptop measures the thermal curve: whichever
/// configuration runs second is punished by heat the first one generated, and
/// on a sustained GPU load that penalty is comfortably larger than the effects
/// being hunted. Interleaving spreads it evenly; rotating stops any
/// configuration living permanently in the coldest slot of each round.
///
/// Rotation is used rather than a shuffle because it is deterministic, and a
/// deterministic ordering is one fewer thing that differs when a surprising
/// result has to be reproduced.
///
/// Note this only helps *within* one process. Burn's configuration is a
/// process-global singleton, so comparisons across fusion configurations
/// happen across processes and the alternation lives in the driver script.
pub fn measure_interleaved<F: FnMut()>(
    device: &Device,
    configurations: &mut [(String, F)],
    rounds: usize,
) -> Vec<TimingSamples> {
    let n = configurations.len();
    let mut collected: Vec<Vec<Duration>> = vec![Vec::with_capacity(rounds); n];

    for round in 0..rounds {
        for offset in 0..n {
            let i = (round + offset) % n;
            let d = time_one_iteration(device, &mut configurations[i].1);
            collected[i].push(d);
        }
    }

    configurations
        .iter()
        .zip(collected)
        .map(|((label, _), durations)| TimingSamples::new(label.clone(), durations))
        .collect()
}
