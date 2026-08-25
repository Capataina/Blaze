# The takeover claims — computed from the committed medians, 2026-08-25

Method: total(N) = fee_seconds + settled_rate x (N - settle_step). The fee is
charged in full; the training steps done during the fee period are credited.
The method predicted the observed N=1200/1800 crossovers before these runs.
Sources: results/all-runs-rollup.csv (medians named per case).

## attention@257 (char-LM, the planner-found intermediate, 3/3 repeats, verified)

- Blaze settles at 33.35 ms/step: **4.6% better than the best stock setting**
  (no fusion, 34.97) and **8.2% better than the worst** (full fusion, 36.32).
- Counting the whole 320 s selection fee, Blaze takes the lead over the BEST
  stock setting **37 minutes into training** (step ~63,650), and over the
  framework default **21 minutes in** (step ~34,756).
- On a ten-hour run: **26 minutes saved against the lucky guess, 47 minutes
  against the framework default.**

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
