# networks — the architectures under test

Each file here defines one network whose only job is to present Burn's fusion engine with a particular **shape of fusion problem**. These are not models anybody would deploy, and their accuracy is irrelevant except as a control variable.

## Why three architectures, and why these three

Testing one architecture risks a false negative that would kill the project wrongly. If an MLP shows no exploitable gap, that could mean the cost model is fine — or it could mean an MLP is simply not the kind of graph that exposes a bad fusion decision. You cannot tell those apart from one workload, and a false negative is the expensive failure here because it ends the project.

So the three are chosen as **fusion topologies, not as models**:

```
                    dominant op    fusion structure       what it stresses
MLP                 matmul         elementwise chains,    the common case; the
                                   reductions, joins      calibration workload
CNN                 conv           layout + spatial       the placeholder score
                                                          lives in this family
Reduction block     softmax /      fusion ACROSS a        the hardest legal cut
                    layernorm      reduction boundary
```

## The map

```
networks/
├─ CLAUDE.md                            this file
├─ mod.rs                               re-exports; the roster of what exists
├─ define_multi_layer_perceptron.rs     residual feed-forward stack — LayerNorm,
│                                       Linear, Gelu, Linear, residual add, xdepth.
│                                       MATMUL-DOMINATED, which turned out to be
│                                       the reason its plan space was flat
├─ define_elementwise_chain.rs          (mul, add, tanh) xN, no matmuls at all.
│                                       Memory-bound by construction, so fusion
│                                       size is the only variable
├─ define_attention_block.rs            QK^T -> scale -> softmax -> @V -> proj.
│                                       Nested matmuls around a REDUCTION
└─ define_convolutional_network.rs      conv3x3 -> relu -> pool2, xdepth.
                                        Layout and spatial fusion; the family
                                        carrying Burn's placeholder score
```

## Current state — 2026-08-23

All four exist and run on Metal. Selected at runtime with `BLAZE_NETWORK=mlp|chain|attention|cnn`.

## Why these four, in theory terms

The MLP alone gave a flat answer — all 32 of its legal partitions landed within 2% of each other while the unfused endpoint won by 18%. The diagnosis is that the MLP is **matmul-dominated**: matmuls are compute-bound and CubeCL already autotunes them hard, so the fusion decision was arguing over a small slice of the runtime.

The operator-fusion literature names three mechanisms by which *partial* fusion beats *full* fusion, and the other three networks each target one:

| Mechanism | Why it produces an interior optimum | Network |
|---|---|---|
| **Register pressure** — each fused op extends the lifetime of inputs, temporaries and partial sums until values spill to local memory | fusing more helps until it suddenly doesn't | `elementwise_chain` |
| **Nested matmuls** — reported to degrade GCN/GraphSAGE under full fusion, with partial fusion staying better | the nesting adds overhead that fusion cannot amortise | `attention_block` |
| **Layout and data movement** — relayout cost depends on size and alignment, which a constant score cannot see | Burn scores this path as a literal `100` | `convolutional_network` |

Reported crossovers sit around three or so fused kernels, beyond which bandwidth saturation, register pressure and occupancy drops bite.

**Terminology trap worth recording, because it is one search away.** "Intermediate fusion" in the general ML literature means something entirely different — combining *modalities* (image, text, audio) at a middle layer, as opposed to early fusion (concatenated inputs) or late fusion (combined predictions). That is a model-architecture question with no connection to kernel fusion. Searching the phrase returns confident, correct, irrelevant answers about multimodal models. The right search terms here are **operator fusion**, **kernel fusion**, **fusion planning**.

## The trap that produced this folder's design

**The first MLP was too small to answer the question, and it took a measurement to notice.**

It was `matmul -> relu -> matmul -> relu -> matmul`: five operations. Two defects, and the second is the subtle one:

1. **Almost no legal partitions.** A five-operation chain gives a plan chooser essentially nothing to choose between, so "does an intermediate plan ever win" was unanswerable by construction.
2. **Matmul-dominated, so fusion was worth ~1%.** Measured: fusing everything beat fusing nothing by 1.10% at 64x512. That figure is a *ceiling* on what any plan chooser could ever recover on that workload. Hunting for a 5% win inside a 1% envelope is hunting for noise.

The rule this produces, which applies to every network added here: **before hunting for a better plan on a workload, measure what fusion is worth on it at all.** If fused-versus-unfused is inside the noise band, that workload cannot answer the question, whatever the plan chooser does.

## Invariants for anything added here

- **The same definition serves timing and correctness.** A network defined twice drifts, and then the accuracy check is validating a different graph from the one that was timed.
- **Shape is a parameter, never a constant.** Depth, width and expansion are the experiment's independent variables; a hard-coded width is a measurement that cannot be swept.
- **Widths straddle powers of two.** Alignment and vectorisation assumptions turn over at those boundaries, and CubeCL's autotune cache buckets dimensions to powers of a base — so 1025 may be served by a kernel tuned at 1024.
- **No dropout, no randomness in the forward path.** The numerical-equivalence check compares two executions of the same graph; anything stochastic makes that comparison meaningless.
