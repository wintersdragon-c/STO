import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt, ticker

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "configs/scaling.json").read_text())
SIZES = CONFIG["edit_counts"]
METHODS = {
    "MEMIT": ("#ff9900", 2.0, 4.0),
    "AlphaEdit": ("#7a1fa2", 2.0, 4.0),
    "STO": ("#0b7d1a", 2.7, 4.8),
}


def points(figure, method, results):
    for n in SIZES:
        run = results / f"figure{figure}-{method.lower()}-{n}"
        path = run / "eight-metrics.json"
        if not path.is_file():
            raise FileNotFoundError(f"Missing {method} metrics for Figure {figure}: {path}")
        protocol = run / "protocol.json"
        if protocol.is_file():
            cfg = json.loads(protocol.read_text())
            if cfg["record_count"] != n or cfg["model_dtype"] != "torch." + CONFIG["dtype"]:
                raise ValueError(f"Unexpected record count or precision in {protocol}")
            if method == "STO":
                params = ROOT / CONFIG["figures"][figure]["sto_hparams"]
                if cfg["hparams"] != json.loads(params.read_text()):
                    raise ValueError(f"STO hyperparameters in {protocol} differ from {params}")
        scores = json.loads(path.read_text())
        yield 100 * scores["eff_success"], 100 * scores["gen_success"], scores["locality_dkl"]


def draw(figure, results, output):
    ds = CONFIG["figures"][figure]["dataset"]
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "STIXGeneral"],
        "font.size": 10, "font.weight": "bold", "xtick.labelsize": 9,
        "axes.labelsize": 11, "axes.labelweight": "bold", "axes.linewidth": 0.7,
        "axes.titlesize": 12, "axes.titleweight": "bold", "legend.frameon": False,
        "mathtext.fontset": "stix", "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.08,
        "figure.dpi": 300, "savefig.dpi": 300,
    })
    fig = plt.figure(figsize=(7.35, 2.05))
    grid = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.08], left=0.065,
                            right=0.99, top=0.82, bottom=0.29, wspace=0.25)
    kl = r"Specificity $\mathbf{D}_{\mathbf{KL}}$ ↓"
    if ds == "zsre":
        panels = [("Efficacy Success ↑", (60, 99), [60, 70, 80, 90]),
                  ("Generalization Success ↑", (55, 90), [60, 70, 80, 90]),
                  (kl, (0.35, 2.00), [0.5, 1.0, 1.5, 2.0])]
    else:
        panels = [("Efficacy Success ↑", (74, 101.5), [80, 90, 100]),
                  ("Generalization Success ↑", (60, 97), [60, 70, 80, 90]),
                  (kl, (0.55, 1.47), [0.6, 0.8, 1.0, 1.2, 1.4])]
    axes = [fig.add_subplot(grid[0, i]) for i in range(3)]
    for ax, (title, limits, ticks) in zip(axes, panels):
        ax.set_xscale("log")
        ax.set_xlim(1800, 11200)
        ax.set_xticks(SIZES, labels=[f"{n//1000}K" for n in SIZES])
        ax.xaxis.set_minor_locator(ticker.NullLocator())
        ax.set_yticks(ticks)
        ax.set_ylim(limits)
        ax.set_title(title, pad=5)
        ax.set_xlabel("Number of Edits")
        ax.grid(True, alpha=0.25, linewidth=0.45)
    for name, (color, width, size) in METHODS.items():
        values = list(points(figure, name, results))
        for ax, ys in zip(axes, zip(*values)):
            ax.plot(SIZES, ys, marker="o", color=color, linewidth=width, markersize=size,
                    label=name, zorder=4 if name == "STO" else 3)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, -0.1), columnspacing=1.4, handlelength=2.4)
    for ext in ("pdf", "png"):
        fig.savefig(output / f"figure{figure}.{ext}")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot GPT2-XL scaling from local FE metrics.")
    parser.add_argument("--figure", choices=CONFIG["figures"])
    parser.add_argument("--results", type=Path, default=ROOT / "outputs")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/figures")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for figure in [args.figure] if args.figure else CONFIG["figures"]:
        draw(figure, args.results, args.output)
