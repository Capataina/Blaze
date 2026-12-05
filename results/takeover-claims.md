# The takeover claims — computed from the committed medians, 2026-08-25

Method: total(N) = fee_seconds + settled_rate x (N - settle_step). The fee is
charged in full; the training steps done during the fee period are credited.
The method predicted the observed N=1200/1800 crossovers before these runs.
Sources: results/all-runs-rollup.csv (medians named per case).

## attention@257 (char-LM, the planner-found intermediate, 3/3 repeats, verified)

- Blaze settles at 33.35 ms/step: **4.9% better than the best stock setting**
  (no fusion, 35.07) and **8.2% better than the worst** (full fusion, 36.32).
- Counting the whole 320 s selection fee (fee-period steps credited), Blaze
  takes the lead over the BEST stock setting **35 minutes into training**
  (step ~60,064), and over the framework default **21 minutes in**
  (step ~34,754).
- On a ten-hour run: **28 minutes saved against the lucky guess, 47 minutes
  against the framework default.**
- Correction, 2026-08-25 (caught by the website session's page builders): an
  earlier version of this section quoted stock-none at 34.97, which was the
  mean of repeats 1 and 3 with the noisy repeat 2 silently excluded — an
  aggregation this file's own method line does not permit. The figure is now
  the median of all three repeats (35.067), the same aggregation the other
  two arms use. The exclusion had understated Blaze's margin (4.6% vs 4.9%).

## attention@258 (full beats none here — and the planner still beat both)

- Blaze 26.04 ms/step: 2.0% better than the best setting (full, 26.57),
  4.7% better than the worst (none, 27.31).
- Takeover vs the best setting at 1 h 28 m; vs the worst at 38 minutes.
- Ten-hour run: 10 minutes saved vs best, 26 vs worst.

## mlp@1025 (the insurance claim - Blaze cannot win on rate here, and does not need to)

- The wrong switch position costs 43% per step (152.2 vs 106.1 ms): a ten-hour
  run becomes 14 h 20 m.
- Blaze's whole insurance premium is its 224 s fee (~0.6% of the run), settled
  rate statistically indistinguishable from the correct setting (+0.02%).

## cnn (the null case, stated because honesty is the house style)

- Both settings within 4% of each other; Blaze ties the winner and charges ~10 s.


## moe (mixture-of-experts on MNIST, the strongest intermediate — 2/2 repeats, verified)

Medians across the two clean round-7 repeats (fee caps raised so both settled
inside the fee phase; windows are pure settled rate at 2.1-2.2% bands). Both
repeats chose the same intermediate `[0][1][rest]` and settled at the same
step, 7957, twice — and both verified bit-identical with the plans proven
distinct.

- Blaze settles at 122.91 ms/step: **13.2% better than the best stock setting**
  (full fusion, 141.52) and **50.7% better than the worst** (no fusion, 249.49).
- **Blaze is ahead of the best stock setting before it finishes selecting.**
  The fee (1035 s to step 7957) buys steps whose mixed rate already beats
  stock full's settled rate, so at the moment of settling stock full has spent
  1126 s against Blaze's 1035 — a 91 s lead with the entire fee charged.
  There is no crossover to wait for.
- On a ten-hour run: **78 minutes saved against the best setting, 303 minutes
  against the worst.**

## lstm_char (Burn's own Lstm, the no-fusion witness — choice reproduced 2/2, verified)

The class verdict is the stock screens' alone: no fusion 274.05 vs full fusion
352.35 ms/step, 22% apart, far outside 2.7-8.7% bands. The planner found it
live twice (settle 2057/2047 across 134 boundaries, the largest space measured
here) and verified within rounding both times (9.51e-10 / 1.16e-10 relative —
the accumulation-order signature of running unfused). Rates below use r2's
clean post-cooldown window (283.43 ms at 2.12%); r1's window was a thermal
staircase and is not quoted (pre-heated search window vs. cold screen).

- Against the **framework default** (full fusion): **19.6% faster**, lead
  taken **25 minutes into training** (step ~4,327), **112 minutes saved per
  ten-hour run.**
- Against a user who already knows to disable fusion: Blaze's settled rate
  measures **3.4% above** stock-none's cold screens and never crosses on these
  numbers. Stated plainly rather than smoothed: part of that gap is the
  measurement asymmetry (Blaze's window arrives pre-heated by its own 15-minute
  fee; the screens are cold), but no clean same-thermal-state comparison exists
  in this data, so the loss stands as measured. Against the A/B run that user
  performed to learn the right setting, Blaze wins as everywhere else.
- The pair moe + lstm_char is the two-pillar story in two workloads: one where
  no stock setting can express the winner, and one where the right stock
  setting is the opposite of the default and Blaze finds it unaided.

## llama_mini and unet_tiny (Wave 4 modern architectures — full-fusion insurance)

Measured on 2026-12-05 across 2 alternating-order repeats (30 s windows,
`results/wave4-2026-12-05/`):

- `llama_mini` (4-layer RMSNorm + RoPE + GQA + SwiGLU on tiny-Shakespeare,
  60 autodiff merge boundaries with cut IDs > 64): Stock Full median
  106.83 ms/step vs. Stock None 133.98 ms/step (**+25.4%** penalty if fusion is
  disabled). Blaze repeat 1 settled cleanly at step 1,923 (253.0 s fee) on
  Burn's full-fusion plan (`105.84 ms/step`, `-0.9%` vs. Stock Full median,
  statistically within noise); repeat 2 hit the 420 s Phase A cap while testing
  multi-cut combinations (`veto=20,75,92`) and is excluded from settled-rate
  medians (`fee_is_lower_bound=true`).
- `unet_tiny` (2-level skip-concat U-Net denoiser on MNIST, 28 autodiff merge
  boundaries): Stock Full median 36.23 ms/step (31.79 ms cold r1, 40.68 ms warm
  r2) vs. Stock None 41.29 ms/step (**+14.0%** penalty when unfused). Both
  Blaze repeats settled cleanly on Burn's full-fusion plan (steps 968 and 1,028;
  34.7 s / 44.1 s fees; settled median `39.34 ms/step`, beating warm Stock Full
  in r2 at `39.69 ms` vs. `40.68 ms` while avoiding the `+14.0%` unfused
  regression). Note: `unet_tiny` `stock_none` on pristine Burn exhibits
  `~2.6e-3` cross-run backward variance from Metal `ConvTranspose2d` atomics
  while `stock_full` and `blaze_adaptive` agree bit-identically and the forward
  probe is deterministic (`25,088` values, `0` differing).
