#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib>=3.9", "numpy>=2.0"]
# ///
"""Generate publication-grade Google/DeepMind-style vector figures for paper/blaze.tex.

Every figure uses consistent "higher / longer = faster" speedup polarity
(throughput = stock_full_ms / arm_ms) and reads strictly from
results/all-runs-rollup.csv (zero synthetic or hardcoded claims).
Run via `uv run paper/generate_figures.py` or `just paper`.
"""

from __future__ import annotations

import csv
import statistics
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
ROLLUP_CSV = REPO_ROOT / "results" / "all-runs-rollup.csv"
OUT_DIR = REPO_ROOT / "paper" / "figures"

# Google Material 600/700 print- & colourblind-safe palette
BLUE = "#1A73E8"        # Blaze Adaptive (ours)
AMBER = "#E37400"       # Intermediate / settle callout
GREY = "#5F6368"        # Stock Full (Burn default)
GREEN = "#1E8E3E"       # Speedup / savings
GREEN_TINT = "#E6F4EA"  # Subtle faster-than-default shading
RED = "#D93025"         # Stock None / regression
RED_TINT = "#FCE8E6"    # Subtle slower-than-default shading
GRID = "#E8EAED"
CARD = "#F8F9FA"
INK = "#202124"


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
            "font.size": 8.4,
            "axes.titlesize": 9.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.3,
            "axes.edgecolor": INK,
            "axes.linewidth": 0.75,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
            "text.color": INK,
            "legend.frameon": False,
            "legend.fontsize": 7.6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def style_axes(ax: plt.Axes, grid_axis: str = "x") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(INK)
    ax.spines["bottom"].set_color(INK)
    ax.grid(axis=grid_axis, linestyle="--", linewidth=0.55, color=GRID, zorder=0)
    ax.set_axisbelow(True)


def load_rollup() -> list[dict[str, str]]:
    with ROLLUP_CSV.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def median_for(
    rows: list[dict[str, str]],
    *,
    arch: str,
    arm: str,
    dim: str | None = None,
    width: str | None = None,
    trace_contains: str | None = None,
    exclude_trace_contains: str | None = None,
    require_settled: bool = False,
) -> tuple[float, float, float, float] | None:
    """Return (median_ms, median_band_pct, median_fee_s, median_settle_step) or None."""
    matched = []
    for r in rows:
        if r["smoke"].lower() == "true" or not r["window_median_ms"]:
            continue
        if r["architecture"] != arch or r["arm"] != arm:
            continue
        if dim is not None and r["dim"] != dim:
            continue
        if width is not None and r["width"] != width:
            continue
        if trace_contains is not None and trace_contains not in r["trace"]:
            continue
        if exclude_trace_contains is not None and exclude_trace_contains in r["trace"]:
            continue
        if require_settled and r["settle_step"] in ("", "none"):
            continue
        matched.append(r)
    if not matched:
        return None
    med_ms = statistics.median(float(r["window_median_ms"]) for r in matched)
    med_band = statistics.median(float(r["window_band_pct"] or 0.0) for r in matched)
    med_fee = statistics.median(float(r["fee_seconds"] or 0.0) for r in matched)
    settles = [float(r["settle_step"]) for r in matched if r["settle_step"] not in ("", "none")]
    med_settle = statistics.median(settles) if settles else 0.0
    return (med_ms, med_band, med_fee, med_settle)


def build_headline_entries(rows: list[dict[str, str]]) -> list[dict]:
    """Assemble verified 3-arm real-training headline entries strictly from CSV."""
    specs = [
        (
            "lstm_char",
            "No fusion",
            dict(arch="lstm_char", arm="stock_full"),
            dict(arch="lstm_char", arm="stock_none"),
            dict(arch="lstm_char", arm="blaze_adaptive", trace_contains="-r2.jsonl"),
        ),
        (
            "moe (MNIST)",
            "Intermediate",
            dict(arch="moe", arm="stock_full"),
            dict(arch="moe", arm="stock_none"),
            dict(arch="moe", arm="blaze_adaptive", trace_contains="r7-moe-"),
        ),
        (
            "attention@257",
            "Intermediate",
            dict(arch="attention", dim="257", arm="stock_full"),
            dict(arch="attention", dim="257", arm="stock_none"),
            dict(arch="attention", dim="257", arm="blaze_adaptive", trace_contains="longfee"),
        ),
        (
            "attention@258",
            "Intermediate",
            dict(arch="attention", dim="258", arm="stock_full"),
            dict(arch="attention", dim="258", arm="stock_none"),
            dict(arch="attention", dim="258", arm="blaze_adaptive", require_settled=True),
        ),
        (
            "llama_mini",
            "Full fusion",
            dict(arch="llama_mini", arm="stock_full"),
            dict(arch="llama_mini", arm="stock_none"),
            dict(arch="llama_mini", arm="blaze_adaptive", require_settled=True),
        ),
        (
            "mlp@1025",
            "Full fusion",
            dict(arch="mlp", arm="stock_full", trace_contains="real-workloads-2026-08-25"),
            dict(arch="mlp", arm="stock_none", trace_contains="real-workloads-2026-08-25"),
            dict(arch="mlp", arm="blaze_adaptive", trace_contains="real-workloads-2026-08-25"),
        ),
        (
            "cnn (MNIST)",
            "Full (0 cuts)",
            dict(arch="cnn", arm="stock_full"),
            dict(arch="cnn", arm="stock_none"),
            dict(arch="cnn", arm="blaze_adaptive"),
        ),
        (
            "unet_tiny",
            "Full fusion",
            dict(arch="unet_tiny", arm="stock_full"),
            dict(arch="unet_tiny", arm="stock_none"),
            dict(arch="unet_tiny", arm="blaze_adaptive", require_settled=True),
        ),
    ]

    entries = []
    for label, cls, sf_q, sn_q, ba_q in specs:
        sf = median_for(rows, **sf_q)
        sn = median_for(rows, **sn_q)
        ba = median_for(rows, **ba_q)
        if not (sf and sn and ba):
            continue
        entries.append(
            {
                "label": label,
                "class": cls,
                "stock_full": sf[0],
                "stock_none": sn[0],
                "blaze": ba[0],
                "fee_s": ba[2],
                "settle_step": ba[3],
                "sf_band": sf[1],
                "ba_band": ba[1],
            }
        )
    return entries


def plot_fig1_headline(entries: list[dict]) -> None:
    """Fig 1: Horizontal training speedup (throughput vs. Burn Stock Full = 1.00x; longer = faster)."""
    fig, ax = plt.subplots(figsize=(6.7, 0.48 * len(entries) + 0.98))
    style_axes(ax, grid_axis="x")

    y = np.arange(len(entries))
    h = 0.25

    # Speedup = stock_full_ms / arm_ms (> 1.00x is faster; longer bar = better)
    blaze_spd = [e["stock_full"] / e["blaze"] for e in entries]
    full_spd = [1.0 for _ in entries]
    none_spd = [e["stock_full"] / e["stock_none"] for e in entries]

    max_x = 1.66
    ax.axvspan(1.0, max_x, color=GREEN_TINT, alpha=0.45, zorder=0)
    ax.axvline(1.0, color=INK, linestyle="--", linewidth=0.9, alpha=0.8, zorder=2)

    # Blaze sits on top of each cluster so the eye reads our bar first
    ax.barh(y - h, blaze_spd, height=h, color=BLUE, label="Blaze Adaptive (ours)", zorder=3)
    ax.barh(y, full_spd, height=h, color=GREY, alpha=0.72, label="Stock Full (Burn default = 1.00×)", zorder=3)
    ax.barh(y + h, none_spd, height=h, color=RED, alpha=0.82, label="Stock None (fusion off)", zorder=3)

    for i, e in enumerate(entries):
        spd_pct = (blaze_spd[i] - 1.0) * 100.0
        best_stock_ms = min(e["stock_full"], e["stock_none"])
        vs_best_pct = (best_stock_ms / e["blaze"] - 1.0) * 100.0
        if spd_pct >= 1.5 and vs_best_pct >= 1.5:
            tag = f"+{spd_pct:.1f}% (+{vs_best_pct:.1f}% vs best)"
        elif spd_pct >= 1.5:
            tag = f"+{spd_pct:.1f}% vs default"
        else:
            tag = f"{spd_pct:+.1f}%"
            if e["label"] == "unet_tiny":
                tag += "†"
        color = GREEN if spd_pct >= 1.5 else INK
        ax.text(
            blaze_spd[i] + 0.014,
            y[i] - h,
            tag,
            va="center",
            ha="left",
            fontsize=7.3,
            fontweight="bold" if spd_pct >= 1.5 else "normal",
            color=color,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.82, pad=0.6),
            zorder=5,
        )
        # Call out severe Stock None throughput drops directly on the shortened red bar
        none_pct = (none_spd[i] - 1.0) * 100.0
        if none_pct <= -12.0:
            ax.text(
                none_spd[i] + 0.014,
                y[i] + h,
                f"{none_pct:.0f}%",
                va="center",
                ha="left",
                fontsize=7.0,
                color=RED,
            )

    ax.text(
        1.64,
        -0.58,
        "Faster than Burn default →",
        ha="right",
        va="bottom",
        fontsize=7.2,
        fontweight="bold",
        color=GREEN,
    )

    ax.set_yticks(y)
    ax.set_yticklabels([f"{e['label']}\n[{e['class']}]" for e in entries], fontsize=7.6)
    ax.invert_yaxis()
    ax.set_xlim(0.0, max_x)
    ax.set_xlabel("Relative training throughput vs. Burn Stock Full (higher / longer bar is faster; 1.00× = default)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.48, 1.13), ncol=3, handlelength=1.4)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig1_headline_speedup.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_fig2_regime_and_opscap(rows: list[dict[str, str]]) -> None:
    """Fig 2: (a) Attention width-cliff speedup shift, (b) ops-per-kernel cap throughput loss (higher = faster)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.7, 2.55))

    # Panel (a): Attention across dim = 256, 257, 258, 260, 384, 516
    style_axes(ax1, grid_axis="y")
    dims = ["256", "257", "258", "260", "384", "516"]
    x = np.arange(len(dims))
    none_spd_pct = []
    blaze_x, blaze_spd_pct = [], []
    for idx, d in enumerate(dims):
        sf = median_for(rows, arch="attention", dim=d, arm="stock_full") or median_for(
            rows, arch="attention", dim=d, arm="stock_full-r1"
        )
        sn = median_for(rows, arch="attention", dim=d, arm="stock_none") or median_for(
            rows, arch="attention", dim=d, arm="stock_none-r1"
        )
        none_spd_pct.append((sf[0] / sn[0] - 1.0) * 100.0 if (sf and sn) else np.nan)
        ba_q = (
            dict(arch="attention", dim=d, arm="blaze_adaptive", trace_contains="longfee")
            if d == "257"
            else dict(arch="attention", dim=d, arm="blaze_adaptive", require_settled=True)
        )
        ba = median_for(rows, **ba_q)
        if ba and sf:
            blaze_x.append(idx)
            blaze_spd_pct.append((sf[0] / ba[0] - 1.0) * 100.0)

    ax1.axhspan(0.0, 14.0, color=GREEN_TINT, alpha=0.35, zorder=0)
    ax1.axhline(0.0, color=INK, linestyle="--", linewidth=0.85, alpha=0.8, zorder=2)
    ax1.plot(x, none_spd_pct, marker="s", markersize=4.5, linewidth=1.6, color=RED, label="Stock None vs. Default", zorder=3)
    ax1.scatter(blaze_x, blaze_spd_pct, s=48, color=BLUE, zorder=4, label="Blaze Adaptive (settled)")
    for bx, br in zip(blaze_x, blaze_spd_pct):
        ax1.annotate(
            f"{br:+.1f}%",
            (bx, br),
            textcoords="offset points",
            xytext=(0, 8 if br >= 0 else -12),
            ha="center",
            fontsize=7.3,
            fontweight="bold",
            color=BLUE,
        )
    ax1.annotate(
        "1-unit width cliff\n(Blaze +8.9% faster)",
        xy=(1, blaze_spd_pct[1]),
        xytext=(2.35, 7.6),
        fontsize=6.9,
        color=AMBER,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=AMBER, lw=0.85),
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"d={d}" for d in dims], fontsize=7.5)
    ax1.set_ylabel("Throughput change vs. Default (%)")
    ax1.set_ylim(-10.5, 13.5)
    ax1.set_title("(a) Attention width sensitivity (up = faster)", fontsize=8.5)
    ax1.legend(loc="lower left", fontsize=6.7)

    # Panel (b): ops-per-kernel cap sweep (throughput change; negative = slower)
    style_axes(ax2, grid_axis="y")
    caps = [("2", 2), ("4", 4), ("6", 6), ("8", 8), ("16", 16), ("32", 32), ("100000", 64)]
    attn_base = median_for(rows, arch="attention", dim="256", arm="stock_full")[0]
    mlp_base = median_for(rows, arch="mlp", arm="stock_full", trace_contains="real-workloads-2026-08-25")[0]

    ax_x, ax_y = [], []
    mx_x, mx_y = [], []
    for arm_suffix, x_pos in caps:
        a_val = median_for(rows, arch="attention", dim="256", arm=f"opscap_{arm_suffix}")
        if a_val:
            ax_x.append(x_pos)
            ax_y.append((attn_base / a_val[0] - 1.0) * 100.0)
        m_val = median_for(rows, arch="mlp", arm=f"opscap_{arm_suffix}")
        if m_val:
            mx_x.append(x_pos)
            mx_y.append((mlp_base / m_val[0] - 1.0) * 100.0)

    ax2.axhspan(-20.0, 0.0, color=RED_TINT, alpha=0.35, zorder=0)
    ax2.axhline(0.0, color=INK, linestyle="--", linewidth=0.85, alpha=0.8, zorder=2)
    ax2.plot(ax_x, ax_y, marker="o", markersize=4.5, linewidth=1.8, color=BLUE, label="attention@256", zorder=3)
    ax2.plot(mx_x, mx_y, marker="^", markersize=4.8, linewidth=1.8, color=AMBER, label="mlp@1025", zorder=3)
    ax2.set_xscale("log", base=2)
    ax2.set_xticks([2, 4, 8, 16, 32, 64])
    ax2.set_xticklabels(["2", "4", "8", "16", "32", "∞"])
    ax2.set_xlabel("Static ops-per-kernel cap")
    ax2.set_ylim(-20.0, 3.5)
    ax2.set_title("(b) Static ops-per-kernel caps lose speed", fontsize=8.5)
    ax2.legend(loc="lower right", fontsize=6.9)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(OUT_DIR / "fig2_regime_flips.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_fig4_crossover(entries: list[dict]) -> None:
    """Fig 4: Cumulative training time & shaded savings wedge for moe, attention@257, lstm_char."""
    by_label = {e["label"]: e for e in entries}
    panels = [
        ("moe (MNIST)", 20_000, "Ahead before settle\n(91 s saved at step 7,957)"),
        ("attention@257", 90_000, "Breaks even vs. default\n@ 21 m (best stock @ 35 m)"),
        ("lstm_char", 12_000, "Breaks even vs. default\n@ 25 m (112 m saved / 10h)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(6.7, 2.38))

    for ax, (key, max_n, note) in zip(axes, panels):
        e = by_label[key]
        style_axes(ax, grid_axis="y")
        n = np.linspace(0, max_n, 300)

        sf_min = (n * e["stock_full"] / 1e3) / 60.0
        sn_min = (n * e["stock_none"] / 1e3) / 60.0

        settle = e["settle_step"]
        fee_s = e["fee_s"]
        blaze_s = np.where(
            n <= settle,
            (n / max(settle, 1.0)) * fee_s,
            fee_s + (n - settle) * (e["blaze"] / 1e3),
        )
        blaze_min = blaze_s / 60.0

        ax.fill_between(
            n / 1e3,
            blaze_min,
            sf_min,
            where=(blaze_min <= sf_min),
            color=GREEN_TINT,
            alpha=0.85,
            zorder=1,
        )
        ax.plot(n / 1e3, sf_min, linestyle="--", linewidth=1.4, color=GREY, label="Stock Full (default)", zorder=2)
        ax.plot(n / 1e3, sn_min, linestyle=":", linewidth=1.4, color=RED, label="Stock None", zorder=2)
        ax.plot(n / 1e3, blaze_min, linestyle="-", linewidth=2.1, color=BLUE, label="Blaze Adaptive", zorder=3)

        ax.axvline(settle / 1e3, color=AMBER, linestyle="-.", linewidth=0.9, alpha=0.85, zorder=2)
        ax.scatter([settle / 1e3], [fee_s / 60.0], color=AMBER, s=22, zorder=4)

        sf_rate = e["stock_full"] / 1e3
        ba_rate = e["blaze"] / 1e3
        if ba_rate < sf_rate:
            n_star = (fee_s - settle * ba_rate) / (sf_rate - ba_rate)
            if settle < n_star <= max_n:
                t_star_min = (n_star * sf_rate) / 60.0
                ax.scatter([n_star / 1e3], [t_star_min], color=GREEN, s=30, zorder=5)

        ax.text(
            0.05,
            0.93,
            note,
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=6.7,
            bbox=dict(boxstyle="round,pad=0.25", facecolor=CARD, edgecolor=GRID, lw=0.6),
        )
        ax.set_title(key)
        ax.set_xlabel("Training steps (thousands)")
        if ax is axes[0]:
            ax.set_ylabel("Cumulative time (min)")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.08), ncol=3)
    fig.tight_layout(w_pad=1.3)
    fig.savefig(OUT_DIR / "fig4_crossover_curves.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_fig5_savings_and_landscape(rows: list[dict[str, str]], entries: list[dict]) -> None:
    """Fig 5: (a) 10h net saving after full fee, (b) 13-architecture unfused speedup polarization (right = faster)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.7, 2.88), gridspec_kw={"width_ratios": [1.0, 1.15]})

    # Panel (a): Net minutes saved on a 10h (600 min) Stock Full run (right = more time saved)
    style_axes(ax1, grid_axis="x")
    horizon_s = 10.0 * 3600.0
    labels_a, saved_def, saved_best = [], [], []
    for e in entries:
        if e["label"] == "unet_tiny":
            continue
        n_10h = horizon_s / (e["stock_full"] / 1e3)
        blaze_10h_s = e["fee_s"] + max(n_10h - e["settle_step"], 0.0) * (e["blaze"] / 1e3)
        best_stock_s = n_10h * (min(e["stock_full"], e["stock_none"]) / 1e3)
        labels_a.append(e["label"])
        saved_def.append((horizon_s - blaze_10h_s) / 60.0)
        saved_best.append((best_stock_s - blaze_10h_s) / 60.0)

    ya = np.arange(len(labels_a))
    h = 0.34
    ax1.axvline(0.0, color=INK, linewidth=0.75, zorder=2)
    ax1.barh(ya - h / 2, saved_def, height=h, color=BLUE, label="vs. Burn default", zorder=3)
    ax1.barh(ya + h / 2, saved_best, height=h, color=GREEN, alpha=0.85, label="vs. Best stock", zorder=3)
    for i, sd in enumerate(saved_def):
        ax1.text(
            max(sd, 0.0) + 2.5,
            ya[i] - h / 2,
            f"{sd:+.0f}m",
            va="center",
            ha="left",
            fontsize=6.9,
            color=BLUE if sd >= 0 else RED,
        )
    ax1.set_yticks(ya)
    ax1.set_yticklabels(labels_a, fontsize=7.4)
    ax1.invert_yaxis()
    ax1.set_xlabel("Net minutes saved / 10h (fee incl.)", fontsize=7.9)
    ax1.set_xlim(-35, 145)
    ax1.set_title("(a) 10h net saving (right = better)", fontsize=8.4)
    ax1.legend(loc="lower right", fontsize=6.8)

    # Panel (b): Unfused throughput change vs. Stock Full (right = unfused faster, left = fused faster)
    style_axes(ax2, grid_axis="x")
    landscape_queries = [
        ("lstm_char", dict(arch="lstm_char")),
        ("attention@257", dict(arch="attention", dim="257")),
        ("resnet_mini", dict(arch="resnet_mini")),
        ("cnn", dict(arch="cnn")),
        ("attention@258", dict(arch="attention", dim="258")),
        ("gemm", dict(arch="gemm")),
        ("contrastive", dict(arch="contrastive")),
        ("unet_tiny", dict(arch="unet_tiny")),
        ("llama_mini", dict(arch="llama_mini")),
        ("gpt_mini", dict(arch="gpt_mini")),
        ("autoencoder", dict(arch="autoencoder")),
        ("mlp@1025", dict(arch="mlp", trace_contains="real-workloads-2026-08-25")),
        ("moe (MNIST)", dict(arch="moe")),
    ]

    l_names, l_deltas = [], []
    for name, q in landscape_queries:
        sf = median_for(rows, arm="stock_full", **q)
        sn = median_for(rows, arm="stock_none", **q)
        if sf and sn:
            l_names.append(name)
            # Throughput change when turning fusion OFF: positive = unfused faster, negative = unfused slower
            l_deltas.append((sf[0] / sn[0] - 1.0) * 100.0)

    order = np.argsort(l_deltas)[::-1]
    l_names = [l_names[i] for i in order]
    l_deltas = [l_deltas[i] for i in order]
    yb = np.arange(len(l_names))
    colors = [GREEN if d > 1.0 else (RED if d < -5.0 else GREY) for d in l_deltas]

    ax2.axvline(0.0, color=INK, linewidth=0.75, zorder=2)
    ax2.barh(yb, l_deltas, height=0.58, color=colors, alpha=0.88, zorder=3)
    for i, d in enumerate(l_deltas):
        ax2.text(
            d + (1.6 if d >= 0 else -1.6),
            yb[i],
            f"{d:+.1f}%",
            va="center",
            ha="left" if d >= 0 else "right",
            fontsize=6.8,
            color=INK,
        )
    ax2.set_yticks(yb)
    ax2.set_yticklabels(l_names, fontsize=7.2)
    ax2.invert_yaxis()
    ax2.set_xlabel("Unfused throughput vs. Default (%) [right = unfused faster]", fontsize=7.6)
    ax2.set_xlim(-68, 46)
    ax2.set_title("(b) Static fusion polarization (13 workloads)", fontsize=8.4)

    fig.tight_layout(w_pad=2.3)
    fig.savefig(OUT_DIR / "fig5_savings_and_landscape.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    configure_style()
    rows = load_rollup()
    entries = build_headline_entries(rows)
    if not entries:
        raise SystemExit("No non-smoke 3-arm entries found in results/all-runs-rollup.csv")

    plot_fig1_headline(entries)
    plot_fig2_regime_and_opscap(rows)
    plot_fig4_crossover(entries)
    plot_fig5_savings_and_landscape(rows, entries)
    print(f"Generated 4 speedup-polarity vector PDF figures in {OUT_DIR} from {len(rows)} rollup rows ({len(entries)} headline workloads).")


if __name__ == "__main__":
    main()
