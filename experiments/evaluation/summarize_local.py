"""Compare the local ablation with the matched, previously trained full and geometry gates."""

import csv

import numpy as np

from experiments.evaluation.settings import (
    EXPLORATION,
    OUT,
    SEEDS,
    SOURCE,
    read,
    save_csv,
    write,
)


def main():
    local = OUT / "local"
    name = "frozen_aligned_local_text"
    last = local / f"runs/{name}_seed{SEEDS[-1]}/complete.json"
    if not last.is_file():
        raise FileNotFoundError(last)
    rows = read(SOURCE / "data/val.json")
    apps, idx = np.unique([r["app"] for r in rows], return_inverse=True)
    size = np.bincount(idx)
    draws = np.random.default_rng(20261203).integers(len(apps), size=(5000, len(apps)))
    results = []
    paired = []
    correct = {}
    for method in ("frozen_aligned_geometry", name, "frozen_aligned_text"):
        root = local if method == name else EXPLORATION
        for seed in SEEDS:
            run = root / f"runs/{method}_seed{seed}"
            cfg = read(run / "config.json")
            assert (
                cfg["trainable_parameters"] == 4259
                and read(run / "complete.json")["base_unchanged"]
            )
            m = read(run / "metrics.json")
            with (run / "predictions.csv").open() as f:
                pred = list(csv.DictReader(f))
            assert [p["id"] for p in pred] == [r["id"] for r in rows]
            correct[method, seed] = np.array([int(p["correct"]) for p in pred])
            assert abs(correct[method, seed].mean() - m["accuracy"]) < 1e-12
            results.append(
                dict(
                    method=method,
                    seed=seed,
                    accuracy=m["accuracy"],
                    mrr=m["mrr"],
                    epoch=m["best_epoch"],
                    epoch10_accuracy=read(run / "fixed_epoch10_metrics.json")[
                        "accuracy"
                    ],
                )
            )
    for before, after in [
        ("frozen_aligned_geometry", name),
        (name, "frozen_aligned_text"),
    ]:
        delta = np.mean([correct[after, s] - correct[before, s] for s in SEEDS], axis=0)
        totals = np.bincount(idx, weights=delta)
        lo, hi = np.quantile(totals[draws].sum(1) / size[draws].sum(1), [0.025, 0.975])
        paired.append(
            dict(
                before=before,
                after=after,
                queries=len(rows),
                apps=len(apps),
                mean_delta=delta.mean(),
                low95=lo,
                high95=hi,
            )
        )
    save_csv(local / "summary.csv", results)
    save_csv(local / "paired_app_intervals.csv", paired)
    write(
        local / "complete.json", dict(seeds=SEEDS, queries=len(rows), test_used=False)
    )
    print("Completed local-only comparison.", flush=True)


if __name__ == "__main__":
    main()
