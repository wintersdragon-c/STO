import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt, ticker
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "configs/residuals.json").read_text())
F3 = CONFIG["figure3"]
F4 = CONFIG["figure4"]
THRESHOLDS = torch.logspace(*F3["threshold_log10_range"], steps=F3["threshold_count"])


def load_residuals(directory, method):
    params = json.loads((directory / "params.json").read_text())
    expected = json.loads((ROOT / CONFIG["hparams"][method]).read_text())
    differences = [k for k, v in expected.items() if params.get(k) != v]
    if differences:
        raise ValueError(f"{directory} differs from {method} in {', '.join(differences)}")
    trace = torch.load(directory / "rseq_residuals.pt", map_location="cpu", weights_only=True)
    entry = next((r for r in trace["layers"] if int(r["layer"]) == CONFIG["layer"]), None)
    if entry is None:
        raise ValueError(f"Missing layer {CONFIG['layer']} in {directory}")
    ids = [int(i) for i in entry["case_ids"]]
    values = torch.as_tensor(entry["residuals"], dtype=torch.float32)
    shape = (CONFIG["num_edits"], CONFIG["hidden_dim"])
    if values.shape != shape or len(ids) != shape[0] or len(set(ids)) != shape[0]:
        raise ValueError(f"Expected {shape} residuals with distinct MCF case IDs in {directory}")
    if not torch.isfinite(values).all():
        raise ValueError(f"Nonfinite residuals in {directory}")
    return ids, values.abs()


def distributions(magnitudes):
    values = magnitudes.flatten()
    fractions = torch.stack([(values < t).float().mean() for t in THRESHOLDS])
    lo, hi = F3["histogram_log10_range"]
    log_values = values.clamp_min(F3["magnitude_floor"]).log10()
    counts = torch.histc(log_values, bins=F3["bins"], min=lo, max=hi)
    if counts.sum() == 0:
        raise ValueError("No residual magnitudes in the histogram range")
    return fractions.numpy(), (counts / counts.sum()).numpy()


def retention(before, after):
    order = torch.argsort(before, descending=True)
    before, after = before[order], after[order]
    size = F4["window_size"]
    ratios = []
    for start in range(0, before.numel() - size + 1, size):
        total = before[start:start + size].sum().item()
        ratios.append(after[start:start + size].sum().item() / max(total, F4["denominator_floor"]))
    return ratios


def save(fig, output, panel):
    fig.savefig(output / f"figure{panel}.pdf")
    plt.close(fig)


def draw_distributions(curves, output):
    edges = torch.linspace(*F3["histogram_log10_range"], steps=F3["bins"] + 1)
    centers = np.float_power(10., ((edges[1:] + edges[:-1]) / 2).numpy()).astype(np.float32)
    panels = [
        ("3a", THRESHOLDS.numpy(), [10.0 ** x for x in F3["threshold_log10_range"]], [1e-5, 1e-3, 1e-1],
         "near-zero threshold $|r| < t$", "sparse entries (%)", 2.0),
        ("3b", centers, [10.0 ** x for x in F3["histogram_log10_range"]], [1e-5, 1e-3, 1e-1, 1.0],
         "$|r|$", "dimension share (%)", 2.3),
    ]
    for i, (panel, x, limits, ticks, xlabel, ylabel, width) in enumerate(panels):
        fig, ax = plt.subplots(figsize=(3.55, 2.35), constrained_layout=True)
        ax.plot(x, curves[0][i] * 100, label="w/o Lasso", linewidth=width)
        ax.plot(x, curves[1][i] * 100, label="STO", linewidth=2.6)
        ax.set_xscale("log")
        ax.set_xlim(*limits)
        ax.xaxis.set_major_locator(ticker.FixedLocator(ticks))
        ax.xaxis.set_major_formatter(ticker.LogFormatterMathtext())
        ax.set_xlabel(xlabel, fontsize=12)
        ax.set_ylabel(ylabel, fontsize=12)
        ax.legend(loc="upper left", borderaxespad=0, fontsize=8)
        ax.grid(True, which="both", alpha=0.25, linewidth=0.4)
        ax.tick_params(axis="x", which="both", length=0)
        ax.tick_params(labelsize=11)
        save(fig, output, panel)


def style_ticks(ax, size):
    ax.tick_params(labelsize=size)
    for tick in ax.get_xticklabels() + ax.get_yticklabels():
        tick.set_fontweight("bold")


def draw_retention(ratios, output):
    size = F4["window_size"]
    starts = F4["band_starts_1based"]
    indices = [(start - 1) // size for start in starts]
    heights = [100 * ratios[i] for i in indices]
    labels = [f"{label}\n{start}-{start+size-1}" for label, start in zip(("High", "Middle", "Low"), starts)]
    ylabel = r"$|\mathbf{r}_{\mathbf{STO}}|\,/\,|\mathbf{r}_{\mathbf{w/o\ L1}}|$ (%)"

    fig, ax = plt.subplots(figsize=(3.55, 2.35), constrained_layout=True)
    ax.bar(range(3), heights, color=["#2c7bb6", "#fdae61", "#d7191c"], width=0.62)
    ax.set_xticks(range(3), labels=labels)
    ax.set_xlabel("Dimension groups sorted by $|r|$ (desc.)", fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.grid(axis="y", alpha=0.25, linewidth=0.4)
    ax.set_ylim(0, max(110, max(heights) * 1.12))
    for i, height in enumerate(heights):
        ax.text(i, height + 1.5, f"{height:.1f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    style_ticks(ax, 9)
    save(fig, output, "4a")

    stop = next((i + 1 for i in range(indices[-1], len(ratios) - 1)
                 if ratios[i + 1] > ratios[i]), len(ratios))
    y = np.asarray(ratios[:stop], dtype=np.float32) * 100
    fig, ax = plt.subplots(figsize=(3.55, 2.35), constrained_layout=True)
    ax.plot(np.arange(1, stop + 1) * size, y, color="#2f2f2f", linewidth=1.35)
    ax.axhline(0, color="#1f1f1f", linewidth=0.7, linestyle="--")
    ax.set_xlabel("Dimension rank sorted by $|r|$ (desc.)", fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_xlim(1, stop * size)
    ax.set_ylim(0, max(110, float(y.max()) * 1.12))
    ax.grid(True, alpha=0.22, linewidth=0.4)
    style_ticks(ax, 11)
    save(fig, output, "4b")


def draw(curves, ratios, output):
    output.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({
        "font.family": "Times New Roman", "mathtext.fontset": "stix",
        "axes.linewidth": 0.6, "legend.frameon": False, "pdf.fonttype": 42,
        "savefig.bbox": "tight", "axes.labelweight": "bold", "font.weight": "bold",
        "savefig.pad_inches": 0.12,
    }):
        draw_distributions(curves, output)
        plt.rcParams.update({
            "savefig.pad_inches": 0.08, "font.weight": "normal", "mathtext.fontset": "custom",
            "mathtext.rm": "STIXGeneral:normal", "mathtext.it": "STIXGeneral:italic:normal",
            "mathtext.bf": "STIXGeneral:bold",
        })
        draw_retention(ratios, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot GPT-J layer 3 residuals for Figures 3 and 4.")
    parser.add_argument("--no-lasso", type=Path, required=True, help="MCF run directory without Lasso")
    parser.add_argument("--sto", type=Path, required=True, help="MCF run directory with STO")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/figures")
    args = parser.parse_args()
    ids, before = load_residuals(args.no_lasso, "no_lasso")
    sto_ids, after = load_residuals(args.sto, "sto")
    if ids != sto_ids:
        raise ValueError("The two runs must use the same MCF case IDs in the same order")
    index = ids.index(F4["case_id"])
    draw([distributions(before), distributions(after)], retention(before[index], after[index]), args.output)
