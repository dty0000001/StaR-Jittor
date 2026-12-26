"""Render the logged StaR experiments as PNG figures."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


BLUE, ORANGE = "#215A85", "#AC512F"
DARK, GRAY = "#15283F", "#556876"


def train_rows(root, run):
    with (root / run / "train.csv").open(newline="", encoding="utf-8") as metrics:
        return [(int(r["epoch"]), float(r["train_loss"])) for r in csv.DictReader(metrics)]


def styling(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color("#B8C7D0")
    ax.tick_params(colors=GRAY, labelsize=10)
    ax.grid(axis="y", color="#E3EAEE", linewidth=.8)
    ax.set_axisbelow(True)


def save(fig, output):
    fig.savefig(output, dpi=180, facecolor="white", bbox_inches="tight", pad_inches=.14,
                metadata={"Software": "StaR-Jittor plot_evidence.py"})
    plt.close(fig)


def plot_loss(root, out):
    jittor = train_rows(root, "jittor-state")
    pytorch = train_rows(root, "pytorch-state")
    assert [e for e, _ in jittor] == [e for e, _ in pytorch]
    fig, (ax, residual) = plt.subplots(2, 1, figsize=(8.2, 4.8), sharex=True,
                                      gridspec_kw={"height_ratios": [2, 1]},
                                      layout="constrained")
    for label, rows, color, marker in (("Jittor", jittor, BLUE, "o"),
                                       ("PyTorch", pytorch, ORANGE, "x")):
        x, y = zip(*rows)
        ax.plot(x, y, linewidth=1.8, marker=marker, markersize=4, label=label, color=color)
    ax.set_title("Same state model, independent training", loc="left", color=DARK,
                 fontsize=13, fontweight="bold")
    ax.set_ylabel("Training cross-entropy")
    ax.legend(frameon=False)
    residual.bar(x, [abs(a[1] - b[1]) for a, b in zip(jittor, pytorch)], color=BLUE)
    residual.set_ylabel("Absolute gap")
    residual.set_xlabel("Epoch (seed 2026)")
    residual.set_xticks(x)
    residual.set_ylim(bottom=0)
    for panel in (ax, residual):
        styling(panel)
    save(fig, out / "loss-alignment.png")


def plot_crop(root, out):
    seeds = [json.loads((root / f"crop-comparison{suffix}.json").read_text(encoding="utf-8"))
             for suffix in ("", "-seed2027")]
    fig, ax = plt.subplots(figsize=(8.2, 3.8), layout="constrained")
    y = 3
    for framework, color in (("jittor", BLUE), ("pytorch", ORANGE)):
        for seed, evidence in zip((2026, 2027), seeds):
            info = evidence["backends"][framework]
            local, wide = [info[k]["clean"]["action_accuracy"] * 100
                           for k in ("local", "context")]
            ax.plot([local, wide], [y, y], color=color, alpha=.7, lw=2)
            ax.scatter(local, y, color="white", marker="o", edgecolor=color, zorder=3, s=64)
            ax.scatter(wide, y, color=color, marker="D", zorder=4, s=30)
            ax.text(80.0, y, f"{local:.2f} to {wide:.2f}%", va="center", color=DARK, fontsize=10)
            y -= 1
    ax.set_yticks([3, 2, 1, 0], ["Jittor 2026", "Jittor 2027", "PyTorch 2026", "PyTorch 2027"])
    ax.set_ylim(-.45, 3.55)
    ax.set_xlim(75, 82.4)
    ax.set_xlabel("Action accuracy (%) on the same 607 regions")
    ax.set_title("Local crop (circle) and wider context (diamond)", loc="left",
                 color=DARK, fontsize=13, fontweight="bold")
    styling(ax)
    save(fig, out / "crop-comparison.png")


def plot_recheck(root, out):
    evidence = json.loads((root / "crop-comparison.json").read_text(encoding="utf-8"))
    measures = evidence["backends"]["jittor"]["context"]["selective"]
    coverage = [100 * v["accepted_regions"] / v["total_regions"] for v in measures]
    accuracy = [100 * v["correct_accepted"] / v["accepted_regions"] for v in measures]
    fig, ax = plt.subplots(figsize=(8.2, 3.8), layout="constrained")
    ax.plot(coverage, accuracy, "o-", color=BLUE)
    for index, (x, y, sample) in enumerate(zip(coverage, accuracy, measures)):
        ax.annotate(f"{sample['threshold']:.2f} ({sample['accepted_regions']}/607)",
                    (x, y), xytext=(-8, -17 if index == 2 else 9),
                    textcoords="offset points", ha="right", fontsize=9, color=DARK)
    ax.set_xlim(35, 105)
    ax.set_ylim(75, 100)
    ax.set_xlabel("Share of regions accepted (%)")
    ax.set_ylabel("Accuracy on accepted regions (%)")
    ax.set_title("Recheck trade-off on the test replay", loc="left", color=DARK,
                 fontsize=13, fontweight="bold")
    styling(ax)
    save(fig, out / "recheck-tradeoff.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, default=Path("results/figures"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    plot_loss(args.results, args.out)
    plot_crop(args.results, args.out)
    plot_recheck(args.results, args.out)
