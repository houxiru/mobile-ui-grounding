"""Summarize click accuracy, coverage and training curves across proposal variants."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt

from experiments.proposals.robust_data import read
from experiments.proposals.robust_train import save_csv


def main():
    plt.switch_backend("Agg")
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="robust_runs")
    a = p.parse_args()
    root = Path(a.runs)
    rows = []
    groups = []
    for f in sorted(root.rglob("metrics*.json")):
        m = read(f)
        name = str(f.parent.relative_to(root)) + (
            "_dedup" if f.stem.endswith("_dedup") else ""
        )
        for v in m["variants"]:
            rows.append({"run": name, **v})
        groups.append({"run": name, **m["group"]})
    if not rows:
        raise SystemExit("No metrics found. Complete training/evaluation first.")
    save_csv(root / "comparison.csv", rows)
    save_csv(root / "stability.csv", groups)
    print("Run | variant | coverage | click accuracy | accuracy when covered")
    for r in rows:
        print(
            r["run"],
            r["variant"],
            f"{r['coverage']:.3f}",
            f"{r['click_accuracy']:.3f}",
            r["accuracy_when_covered"],
        )
    fig, ax = plt.subplots(figsize=(10, 4))
    names = list(dict.fromkeys(r["run"] for r in rows))
    variants = list(dict.fromkeys(r["variant"] for r in rows))
    for name in names:
        rs = {r["variant"]: r for r in rows if r["run"] == name}
        ax.plot(
            range(len(variants)),
            [rs[v]["click_accuracy"] if v in rs else float("nan") for v in variants],
            marker="o",
            label=name,
        )
    ax.set_xticks(range(len(variants)), variants, rotation=30)
    ax.set_ylabel("Click accuracy")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(root / "comparison.png", dpi=160)
    plt.close(fig)
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    for f in root.glob("*/history.csv"):
        with open(f) as handle:
            hist = list(csv.DictReader(handle))
        axs[0].plot(
            [int(r["epoch"]) for r in hist],
            [float(r["train_grounding_loss"]) for r in hist],
            label=f.parent.name,
        )
        axs[1].plot(
            [int(r["epoch"]) for r in hist],
            [float(r["val_macro_accuracy"]) for r in hist],
            label=f.parent.name,
        )
    axs[0].set_ylabel("Training grounding loss")
    axs[1].set_ylabel("Validation macro accuracy")
    for ax in axs:
        ax.set_xlabel("Epoch")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(root / "training_curves.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
