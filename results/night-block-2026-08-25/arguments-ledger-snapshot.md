# The arguments for Blaze — running ledger

Kept per the owner's instruction (2026-08-25, goal set): every argument that puts
Blaze ahead, collected as the class-hunt runs. Each carries its receipt. Three
tiers: PROVEN (measured, in the record), NEW TONIGHT (measured tonight, to be
promoted), CANDIDATE (will become an argument if tonight's evidence lands).

## Proven, with receipts

1. **An interior optimum exists that no framework setting can express.**
   Attention: the intermediate partition beats full fusion by 4.22% and no-fusion
   by 7.49%, at 7–17x signal-to-noise, computing bit-identical logits. A user who
   guesses perfectly still cannot have it. (Bench, 070744d; record's gate entry.)
2. **The value of fusion spans three orders of magnitude across architectures**
   (+1411% chain to −29% at the matrix extreme), so no fixed policy serves all.
   (Result matrix + classification snapshot.)
3. **The alignment cliff: one row off a power of two flips the class.** mlp@1024
   wants full fusion, mlp@1025 wants none (forward regime); the governing variable
   is divisibility of the matmul inner dim by the vector width. A cost model that
   counts operations cannot see a units digit. (Width sweep, bench CLAUDE.md.)
4. **Attention's width sensitivity has NO known mechanism** — dim 384 is divisible
   by 128 and still refuses fusion. Even the people who found the alignment rule
   cannot model this one; measurement does not need to. (Width sweep.)
5. **The downside is structurally bounded.** The framework's own plan is always a
   candidate, so Blaze can never settle on a worse rate; the worst case is the
   one-off fee. (Design + every branch-2 run.)
6. **Against the real alternative — running the A/B yourself — Blaze wins 52–92%
   on every workload measured.** The lucky-guess comparison gifts the user a free
   correct answer; the honest comparison charges them for finding out. (N=1200.)
7. **Blaze beats even the lucky guess outright where the interior optimum lives**
   (attention, −1.5% at N=1200 with the whole fee charged, widening every step).
8. **Selection costs almost nothing because measurement steps are real training
   steps** — the fee is the penalty of suboptimal plans, not lost time. Break-even
   ~11 s of training on attention.
9. **Correctness is gated, not assumed.** The live path fingerprints its winner
   against the framework's plan, proves the two probes executed different plans
   (dispatch tally), rejects a fast-but-wrong plan permanently, and re-verifies
   automatically after drift re-selection. (Task 27, 99df1a6 + dff6f32.)
10. **The patch is free when unused**: |overhead| <= 0.14%, an order of magnitude
    below the smallest claimed effect. Off by default; one line of burn.toml.
11. **The gap in the framework is structural, not tuning.** Burn has NO partition
    ranking at all — it greedily fuses everything, then picks a fuser per block;
    the famous cost model never sees an alternative partition. (Verified in
    source, three independent confirmations.)
12. **Drift is handled**: the settled winner is re-checked on an exponential
    backoff; a 6,000-step run reopened selection at the horizon, re-settled and
    re-verified without intervention.

## New tonight (measured, to be promoted into the record)

13. **The backward pass multiplies the plan space by an order of magnitude**
    (cnn 0 -> 16 mergeable boundaries, mlp 5 -> 51, attention ~5 -> 99). Static
    cost models face a combinatorially harder problem exactly where training
    happens; measurement's cost grows only linearly with candidates tried.
14. **Class membership is regime-dependent, and only a measuring planner notices.**
    mlp@1025 wants NO fusion at inference (−19%) and FULL fusion under training
    (full beats none by 34% — 109.7 vs 166.9 ms/step, both arms measured
    directly). A static model tuned on either regime is wrong in the other, in
    opposite directions. The planner adapted correctly in both.
15. **The planner refuses phantom wins under pressure.** Handed a ~100-candidate
    space of noisy single cuts under training, it kept the framework's plan at
    3 sigma rather than manufacturing a winner — the statistical discipline that
    makes its wins believable is itself demonstrable.
16. **Training changes the graph so much that a conv net goes from nothing-to-
    decide (0 boundaries) to a real decision space (16)** — the regime where
    fusion planning matters most is exactly the one static models were not
    calibrated on.

## Candidate (pending tonight's evidence)

- **A training-regime intermediate exists** (if the ops-cap sweep or forced-
  boundary probes find one): the flagship claim extends from inference into
  training. If it does NOT: the honest claim is "at training, Blaze ties the
  best setting everywhere at a bounded fee, and wins at inference" — still ahead
  of every alternative, and stated with the separator evidence.
- **The forecast method is validated**: fee + rate x (N − settle_step) predicted
  the observed crossover at N=1200/1800 before tonight; if tonight's windows
  reproduce branch-2-era rates, the 10-hour projections inherit that validation.
- **Cross-arm loss identity at machine precision under real training**: smoke
  showed arms sharing a plan agree to every printed digit, and arms differing in
  plan differ by one unit in the 7th significant figure — the f32 accumulation
  signature, exactly as theory says. If it holds across the full runs, "fusion
  changes time, never mathematics" gets its training-regime receipt.

## Owed in the morning summary (chat)

- The class map under training: which of the original trio held, what replaced
  the defectors, the screen results per candidate.
- The final one-per-class trio with the measured protocol numbers (fee, settled
  rate, band) x 3 repeats.
- The 10-hour forecasts per class with the fee charged and fee-period steps
  credited: total(N) = fee_seconds + rate x (N − settle_step).
- The full argument list above, updated.
- Everything tried and discarded, named as such.

## Appended after the first timing block (27 runs + screens + sweep, 2026-08-25)

17. **The planner adapted correctly on all three original architectures under
    training, at 3 repeats each**: kept full on the CNN (tied the winner at
    12.53 vs 12.34 ms), correctly picked FULL on the defected mlp@1025 (situated
    at 105.7-106.4 vs stock-full 106.1, with stock-none at 152.2 — a 30% wrong-
    guess penalty it protected the user from), tied full on attention@256.
    Zero wrong settles in nine adaptive runs.
18. **Class predictions from cheap forward screens transfer SOMETIMES — and you
    cannot know which times without measuring.** attn@257's forward no-fusion
    verdict survived into training (none beats full by 4.2% at ~6x band, both
    repeats); mlp@1025's did not (flipped to full). A practitioner following the
    forward-only table would be right on one and 30% wrong on the other, with no
    way to tell which is which from the table.
19. **The no-fusion class EXISTS under training** — attention dim 257, found by
    the screen the shape flags made cheap: 34.69/34.76 ms unfused vs 36.20/36.31
    fused, ~4.2%, bands ~0.7%. The one-row-off-alignment story now has a
    training-regime witness.
20. **The selection fee is the price of the plan space, and it amortises
    regardless**: fees ran 10 s (cnn, small space) to 240 s (mlp, 51 boundaries
    at 106-152 ms steps). Even the worst is 0.67% of a ten-hour run. The fee
    scales with what there is to measure; the saving scales with how long you
    train.

## Open as of round 2 (in flight)

- Whether the planner FINDS attn257's no-fusion win live (3-arm protocol
  running) — if yes, the no-fusion class has full receipts.
- The intermediate class under training: cap-4 on attention reads ~1% below
  bracketed references (under 2x band — a lead, not a result); refinement
  running. MLP cap probes running (a 46 ms full-vs-none gap leaves room for a
  middle plan). If both miss: build the mixture-of-experts training workload
  (the strongest forward intermediate, -11.4%) and screen it.

## Appended after the 10-hour forecast arithmetic (27-run medians)

21. **The wrong guess costs HOURS at scale; Blaze costs minutes.** At a 10-hour
    horizon on the mlp workload, the wrong switch position turns the run into
    14.34 hours (+4.3 h); Blaze's whole insurance premium is 224 s (0.6%).
    On attention the wrong guess costs +31 min against Blaze's 402 s. The fee
    is fixed while the wrong-guess penalty scales with the run.
22. **Blaze's settled rate is statistically indistinguishable from the best
    setting on every architecture** — mlp a dead tie (+0.02%), attention and
    cnn within ~1 noise band. The 10-hour "cost" of Blaze is the fee plus rate
    noise, bounded and shrinking as a fraction forever.

## Appended after the drift analysis (owner's curve-not-average instinct, vindicated)

23. **The within-window drift check found a real mechanism and it favours Blaze.**
    24/27 windows are flat beyond their own band (the flat-rate forecast holds);
    the only 3 drifting are attention's Blaze arm, falling -2.8 to -3.8% through
    the window in all three repeats — the settled plan's kernels warming INSIDE
    the window, because the plan switch happens at settle while the stock arms
    warmed before their windows. Blaze's measured settled rate therefore slightly
    OVERSTATES its long-run cost: last-100 means converge to stock-full's rate.
    The honest long-run claim strengthens to fee-only. Protocol refinement for
    the record: discard ~100 post-settle steps from the Blaze window, mirroring
    the stock arms' warm-up exclusion.

## Appended after round 3 — the training-regime intermediate, planner-found

24. **THE FLAGSHIP, NOW IN THE TRAINING REGIME: the planner found an interior
    optimum live, on real training steps, three times out of three.** On
    attention@257 (char-LM, real gradients) blaze settled on the SAME
    intermediate partition ([0 1][2 3][rest welded]) in all three repeats,
    verified bit-identical with the two plans proven to execute differently,
    at 33.35 ms/step — beating stock-none (35.07) by 4.9% and stock-full
    (36.32) by 8.2%. No setting of the framework's switch can express it.
    Fee ~320 s; repaid in minutes at these rates.
25. **The two-setting switch is doubly insufficient.** attn257's stock screens
    said "no fusion wins here" — and the planner then beat no-fusion itself by
    4.9%. The better of Burn's two settings was still 5% short of what the
    same hardware, same graph, same numerics could do. A user cannot reach
    this plan at any price without measurement.
26. **Hypothesis promoted by the same result: the no-fusion class may be
    structurally rare under training.** Unfused is just the all-cuts endpoint
    of the partition lattice; wherever it beats full fusion, a partition
    dominating it may exist (attn257: it did). Round 4 tests the last two
    forward no-fusion candidates (attn@258, mlp@1026); if both fail to be
    no-fusion-class, "every forward no-fusion cell measured becomes
    intermediate-class when a planner can search" is the finding — a stronger
    argument than the class member would have been.
27. **The equivalence gate's honesty showed both of its faces in one night**:
    eight runs settled on the framework's plan and said "nothing to verify"
    rather than claiming a vacuous pass; one run (cnn r1) chose a plan that
    dispatched identically to the reference and the gate filed INCONCLUSIVE
    rather than let two indistinguishable executions prove anything; three
    runs (attn257) exercised the full gate and verified. No overclaim anywhere.

## Final entries — round 4 and the closed hunt

28. **The no-fusion class is EMPTY under training — six of six forward members
    measured.** mlp@1025/1026/2049 and attn@384 defect to full; attn@257 and
    attn@258 are dominated by planner-found intermediates. "Turn fusion off"
    was never a class of its own: it was the shadow an unsearchable
    intermediate cast on a two-position switch. The advice the forward tables
    imply ("sometimes disable fusion") is, under training, always beatable —
    and only a measuring planner can reach what beats it.
29. **The planner found intermediates on BOTH sides of the switch's verdict:**
    attn257 (where none beat full) and attn258 (where full beat none), same
    architecture family, adjacent widths, different stock verdicts, both
    dominated by measured partitions — settle 6447-7077, verified, reproduced.
30. **The 10-hour poster, training regime:** on attn257 a 10-hour run at the
    framework default becomes 9.21 h under Blaze — 47 minutes saved against
    stock's own plan, 27 minutes against the lucky guess, with the whole
    319 s fee charged and the fee-period steps credited.
31. **Moe is the strongest intermediate and it wins before it finishes paying:**
    the planner chose `[0][1][rest]` over 75 boundaries in both repeats,
    settled at the same step (7957) twice, verified bit-identical with the
    plans proven distinct — 13.2% past stock's best setting, 50.7% past its
    worst, and already 91 s ahead of the best setting at the moment of
    settling, fee fully charged. Round-7 clean windows, 2.1-2.2% bands.
32. **The no-fusion class has a real-training witness, and the planner found
    it unaided:** Burn's own Lstm (dropout, AdamW, real backward pass) runs
    22% faster unfused on stock's own screens; Blaze chose no fusion across
    134 boundaries — the largest plan space measured — in both repeats
    (settle 2057/2047) and verified it within rounding both times. 19.6%
    faster than the framework default; 112 minutes saved per ten hours.
33. **The two-regime flip is now a complete story:** every forward-only
    no-fusion winner defected to full under training (11 shape variants),
    and the training regime then produced its own no-fusion winner on an
    architecture family (recurrent) the forward screens never flagged. The
    right setting depends on regime and architecture jointly — nothing
    static can know it.
34. **A tie is an argument too:** gemm's endpoints sit 5.4% apart inside
    5-14% bands, so the screening rule refused it a planner run. Where the
    setting cannot be resolved, the whole cost of not knowing is one bounded
    fee — and stock's A/B to learn the same "either" costs more.
35. **The measurement asymmetry runs against Blaze, measured:** a
    fee_is_lower_bound window under-sold moe's settled rate by ~1%
    (124.4 mixed vs 122.6/123.2 clean), and every Blaze window arrives
    pre-heated by its own fee while stock screens start cold. Where the
    protocol errs, it errs low on Blaze's wins.
