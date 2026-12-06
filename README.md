# Blaze — Contract-Guarded Adaptive Kernel Fusion for Dynamic Tensor Operations

> **Let the real GPU choose the fusion partition — and prove the choice still holds.**
>
> 🧪 **[Interactive Apple M5 Metal Lab (`capataina.dev/blaze`)](https://capataina.dev/blaze/)** · 📄 **[Technical White Paper (`paper/blaze.pdf`)](paper/blaze.pdf)** · ⚖️ **[Apache-2.0 License](LICENSE)** · 📊 **[154 Committed Raw Traces](results/all-runs-rollup.csv)**

Deep-learning frameworks like [Burn](https://github.com/tracel-ai/burn) fuse tensor operations greedily with a fixed rule and give users only a binary switch (`fusion on` vs. `off`). **Blaze** sits above Burn's fuser, measures candidate partitions on **live training steps** (including intermediate partitions stock Burn cannot express), rejects any plan that changes a prediction, and locks in the winner with zero model-code changes.

---

## Headline Results (Real Training on Apple M5 · Metal · Burn `2c06be35`)

Every figure below comes from committed full-training runs (`forward + backward + optimiser`) in [`results/all-runs-rollup.csv`](results/all-runs-rollup.csv) and [`results/takeover-claims.md`](results/takeover-claims.md) — wins reported beside losses.

| Workload | Discovered Class | Stock Full (Default) | Stock None | **Blaze Adaptive** | **vs. Default** | **vs. Best Stock** | 10h Run Saving (Derived) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `moe` (MNIST) | **Intermediate** | `141.52 ms` | `249.49 ms` | **`122.91 ms`** | **−13.2%** | **−13.2%** | **78 min** vs. best (ahead before settle) |
| `lstm_char` (Shakespeare) | **No fusion** | `352.35 ms` | `274.05 ms` | **`283.43 ms`** | **−19.6%** | `+3.4%`¹ | **112 min** vs. default |
| `attention@257` (Shakespeare) | **Intermediate** | `36.32 ms` | `35.07 ms` | **`33.35 ms`** | **−8.2%** | **−4.9%** | **28 min** vs. best · **47 min** vs. default |
| `attention@258` (Shakespeare) | **Intermediate** | `26.57 ms` | `27.31 ms` | **`26.04 ms`** | **−2.0%** | **−2.0%** | **10 min** vs. best · **26 min** vs. worst |
| `mlp@1025` (MNIST) | **Full fusion** | `106.10 ms` | `152.20 ms` | **`106.12 ms`** | `+0.02%` | `+0.02%` | Avoids **+43%** wrong-switch penalty (`~0.6%` fee) |
| `llama_mini` (Shakespeare) | **Full fusion** | `106.83 ms` | `133.98 ms` | **`105.84 ms`** | `-0.9%` | `-0.9%` | Avoids **+25%** unfused penalty (`60` cuts, IDs `>64`) |
| `unet_tiny` (MNIST) | **Full fusion** | `36.23 ms` | `41.29 ms` | **`39.34 ms`** | `+8.6%`² | `+8.6%`² | Avoids **+14%** unfused penalty (`~39 s` fee) |
| `cnn` (MNIST) | **Full fusion** | `12.34 ms` | `12.86 ms` | **`12.53 ms`** | `+1.5%` | `+1.5%` | Null case (`0` merge cuts, `~10 s` fee) |

<sub>¹ Honest caveat: `lstm_char` settled `19.6%` faster than Burn's default, but measured `+3.4%` behind cold `stock_none` screens (Blaze's window ran pre-heated after its 15-minute selection phase). The gap is reported as measured rather than smoothed.</sub><br/>
<sub>² Honest caveat: on `unet_tiny`, cold repeat-1 `stock_full` ran at `31.79 ms`, pulling the 2-repeat `stock_full` median down; on warm repeat-2 both arms ran full fusion with Blaze at `39.69 ms` vs. `stock_full` `40.68 ms`. Both Blaze repeats settled on Burn's default in `35–44 s`.</sub>

```mermaid
xychart-beta
    title "Settled Step-Time Reduction vs. Burn Default (Higher % Saved Is Faster)"
    x-axis ["lstm_char", "moe", "attn@257", "attn@258", "mlp@1025"]
    y-axis "Speedup vs. Stock Full (%)" 0 --> 22
    bar [19.6, 13.2, 8.2, 2.0, 0.0]
```

### Why Static Fusion Fails: Regimes Flip Across Width & Autodiff

No static heuristic predicts which partition wins on a given graph and device:

```text
  Workload              Forward-Only Verdict       Real-Training Verdict (+ Backward)
  ────────────────────────────────────────────────────────────────────────────────────
  mlp @ width 1024      ██████████ full fusion     ██████████ full fusion
  mlp @ width 1025      ▪▪▪▪▪▪▪▪▪▪ no fusion -19%  ██████████ full fusion (inverts! +43% penalty if off)
  attention @ 257       ▪▪▪▪▪▪▪▪▪▪ no fusion       ███│██████ intermediate (-4.9% past best stock)
  moe (4 experts)       ███│██████ intermediate    ███│██████ intermediate (-13.2% past best stock)
  lstm_char (Burn LSTM) (not flagged forward)      ▪▪▪▪▪▪▪▪▪▪ no fusion (-19.6% vs default)
```

---

## How Blaze Works

```mermaid
flowchart LR
    A["1. Discover & Warm Up<br/>(record Burn's accepted merges)"] --> B["2. Pilot Cull<br/>(drop plans >50% slower)"]
    B --> C["3. Rotated Passes<br/>(real training steps, 3σ gate)"]
    C --> D["4. Equivalence Gate<br/>(2 probes: winner vs default)"]
    D -->|matches & distinct| E["5. Lock Winner<br/>(exponential drift re-checks)"]
    D -->|diverges or fails| F["Permanent Fallback<br/>(Burn default)"]
```

### Live Terminal Experience (`trace = "terminal"`, default)

When `planner = "adaptive"` is set in `burn.toml`, Blaze streams an inline Homebrew-style ANSI board to `stderr` strictly **between** timed candidate windows (zero timing contamination, zero alternate-screen hijack, auto-degrades to plain lines when piped):

```text
BLAZE  locked split @ #12 · 122.9 ms/step (-13.2% vs Burn default)
────────────────────────────────────────────────────────────────────────────────
  PLAN                 KERNEL MAP   RESULT               STEP TIME   VS STOCK
  ★ split @ #12        ███│██████   winner · verified    122.9 ms    -13.2%
  · split @ #12, #27   ███│███│██   tested               126.4 ms    -10.7%
  · split @ #27        ██████│███   tested               139.8 ms     -1.2%
  · full fusion        ██████████   Burn default         141.5 ms    baseline
  ✕ split @ #38        ████████│█   dropped in pilot     219.0 ms    +54.8%
  ✕ no fusion          ▪▪▪▪▪▪▪▪▪▪   dropped in pilot     238.1 ms    +68.3%
────────────────────────────────────────────────────────────────────────────────
  ✓ outputs match (41 vs 58 kernels, bit-identical) · pays back tuning in 412 steps
    est. saving: ~7m 55s per 1h run · next drift check at step 5,000
```

### Cost Model: Total Training Time & Crossover (`N*`)

Selection runs on **real training steps** that update model weights, so the only cost is the delta of suboptimal steps:

```text
  Cumulative Time
    ▲                              ╱  Stock Burn (default)
    │                            ╱
    │                         ╱ ·  Blaze Adaptive (slower slope)
    │                       ╱·
    │                     ╳  ◀── Crossover N* = net_fee / (slow_step - fast_step)
    │                  ·╱        (for MoE, Blaze is already ahead BEFORE settling!)
    │  [selection]  ·╱
    │    fee      ·╱
    └────────────┴──────────────────────────────────────────────▶ Training Steps (N)
```

---

## Quick Start

### 1. Reconstruct Vendored Burn Checkouts

Requirements: Apple Silicon Mac (Metal) for GPU runs — or any Linux/macOS host for CPU-only verification (`just verify-cpu`) — plus Rust (`rust-toolchain.toml` pins `1.96.0`), `git`, and [`just`](https://github.com/casey/just).

```bash
git clone https://github.com/Capataina/Blaze
cd Blaze
./scripts/setup-burn.sh   # builds pristine vendor/burn-stock + patched vendor/burn-blaze
```

### 2. Opt In With Three Lines (Zero Training-Loop Changes)

```toml
# burn.toml
[fusion]
planner = "adaptive"
trace = "terminal"   # default: live KERNEL MAP board on TTY, plain lines if piped ("off" silences)
cache = "on"         # default: contract-guarded .blaze/plans.json reuse ("off" forces cold select)
```

```rust
fn main() {
    blaze_burn::engage_if_configured(); // no-op when planner = "static"
    // ... existing Burn device, model, and training loop unchanged ...
    if let Some(choice) = blaze_burn::describe_choice() {
        println!("blaze: {choice}");
    }
}
```

### 3. Run Benchmarks & Verification

```bash
just verify           # workspace tests (L1 + L2 + proptest + burn-fusion patch + Python E2E), clippy -D warnings, rustfmt
just test-gpu         # Layer 3 real Apple Metal GPU E2E tests (#[ignore] hardware suite)
just verify-baseline  # pristine burn-stock control binary tests and clippy
just verify-cpu       # GPU-free Linux CI gate (CPU burn/flex + burn-fusion + CLI + Python E2E)
just paper            # regenerate vector figures from all-runs-rollup.csv and compile paper/blaze.pdf via tectonic

# Run a live training smoke test or offline plan selection
cargo run --release -p blaze-bench -- train moe --smoke
cargo run --release -p blaze-bench -- select
./scripts/run-real-workloads.sh --full
```

---

## Architecture & Repository Layout

```text
Blaze/
├─ crates/
│  ├─ blaze-core/       Zero-dep planner engine: enumeration, confirmation, equivalence, stats, drift, guard/
│  ├─ blaze-burn/       Burn runtime adapter: sync hook, live scheduler, .blaze/plans.json cache, ANSI KERNEL MAP
│  ├─ blaze-workloads/  Shared 16 forward + 12 training workloads incl. llama_mini & unet_tiny (burn-blaze & burn-stock)
│  ├─ blaze-bench/      Patched-Burn CLI runner (clap subcommands) + CLI & Metal GPU E2E tests
│  └─ blaze-baseline/   Pristine burn-stock control CLI (own Cargo.lock via [patch], prices patch overhead)
├─ .github/workflows/   Linux CPU CI running just verify-cpu on every push and pull request
├─ paper/               8-page technical white paper (blaze.tex, compiled blaze.pdf) & reproducible generate_figures.py
├─ patches/burn.patch   Minimal tracked diff against tracel-ai/burn@2c06be35
├─ scripts/             setup-burn.sh, benchmark drivers, PEP 723 rollup/agreement tools & unittest suite
├─ results/             154 committed raw .jsonl traces, all-runs-rollup.csv, and takeover-claims.md
├─ research/            5 dated compiler-policy packets (TVM, XLA, FusionStitching, TorchInductor)
├─ LICENSE              Apache-2.0 license
├─ burn.toml            Runtime fusion & telemetry config
└─ rust-toolchain.toml  Pinned Rust 1.96.0 + rustfmt + clippy
```

Each crate and top-level folder with local invariants carries a concise `<120`-line `README.md`.

---

## Guarantees, Honest Limits & Prior Art

### Invariants

- **Never breaks a training run:** Any build error, probe panic, or numerical mismatch falls back permanently to Burn's default greedy plan.
- **Zero-cost when disabled:** Leaving `planner = "static"` keeps the hot path indistinguishable from stock Burn (priced against pristine `blaze-baseline`).
- **Proof before claims:** Every published figure cites its pinned Burn revision, machine, noise band, and committed `.jsonl` trace; derived horizon projections are explicitly labelled.

### Current Scope & Honest Boundaries

- **Single device / single Burn revision:** All GPU performance claims are measured on Apple M5 Metal at `tracel-ai/burn@2c06be35`. The mechanism and validity contracts are backend-agnostic; exact speedup magnitudes on CUDA/Vulkan remain unmeasured here.
- **Short runs don't pay back:** For a 2-minute job, leave static defaults on — adaptive planning targets multi-minute to multi-hour training (or repeated restarts warm-starting from `.blaze/plans.json`).
- **Thermal asymmetry reported transparently:** Where long selection searches pre-heat a passive laptop GPU relative to cold control screens (`lstm_char` `+3.4%`, `unet_tiny` cold r1 vs. warm r2), raw measured figures are reported alongside the thermal note rather than smoothed.

### Related Work

| System | Approach | Difference in Blaze |
| :--- | :--- | :--- |
| **FusionStitching** (Alibaba) | Beam search + cost model on static graphs (AOT) | Runtime hardware measurement in dynamic eager Rust |
| **AutoTVM / Ansor** | Offline schedule search on real hardware | Graph-level partition selection riding on live training steps |
| **Welder / Apollo / DNNFusion** | Static-graph fusion partitioning compilers | No static whole-graph AOT compilation phase |
| **TensorRT** | Build-phase closed tactic selection | Open, framework-level Rust planner over Burn |
| **CubeCL `LocalTuner`** | Runtime kernel-implementation autotuning | Blaze operates one level above: which ops merge into one kernel |

---

## License

Licensed under the **Apache License, Version 2.0** — see [`LICENSE`](LICENSE). Upstream Burn and CubeCL retain their own licenses.
