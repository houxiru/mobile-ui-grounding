"""Matched nested training-size/context comparison on 300 fixed development queries."""

import csv

import numpy as np

from experiments.ranking.settings import HERE, PROTOCOL, read, sha, write
from grounding.io import save_csv


def csvread(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def main():
    sizes = PROTOCOL["train_sizes"]
    methods = PROTOCOL["methods"]
    seeds = PROTOCOL["seeds"]
    original = read(HERE / "data/val.json")
    ref = {r["id"]: r for r in original}
    ids = sorted(ref)
    assert original[:50] == read(HERE / "data/val_old50.json")
    assert read(HERE / "data/train_2000.json")[:200] == read(
        HERE / "data/train_200.json"
    )
    records = []
    preds = {}
    initials = {}
    summary = []
    for size in sizes:
        for method in methods:
            for seed in seeds:
                run = HERE / f"runs/n{size}/{method}_seed{seed}"
                assert read(run / "complete.json")["complete"]
                cfg = read(run / "config.json")
                assert cfg["protocol"] == PROTOCOL and cfg["train_size"] == size
                assert cfg["train_sha256"] == sha(
                    HERE / f"data/train_{size}.json"
                ) and cfg["val_sha256"] == sha(HERE / "data/val.json")
                initials.setdefault(seed, set()).add(cfg["initial_crop_hash"])
                h = csvread(run / "history.csv")
                best = read(run / "best_epoch.json")
                maximum = max(float(r["val_accuracy"]) for r in h)
                assert len(h) == 10 and best["epoch"] == next(
                    int(r["epoch"]) for r in h if float(r["val_accuracy"]) == maximum
                )
                assert all(
                    int(r["train_queries"]) == size
                    and int(r["forwards_per_query"]) == 1
                    for r in h
                )
                rows = csvread(run / "predictions.csv")
                assert len(rows) == 300 and {r["id"] for r in rows} == ref.keys()
                assert all(
                    int(r["target"]) == ref[r["id"]]["target"]
                    and int(r["n_candidates"]) == len(ref[r["id"]]["boxes"])
                    for r in rows
                )
                assert all(r["correct"] == r["click_correct"] for r in rows)
                preds[size, method, seed] = {r["id"]: int(r["correct"]) for r in rows}
                records.append(
                    {
                        "train_size": size,
                        "method": method,
                        "seed": seed,
                        **read(run / "metrics.json"),
                    }
                )
    assert all(len(x) == 1 for x in initials.values())
    save_csv(HERE / "per_run_metrics.csv", records)
    for size in sizes:
        for method in methods:
            rr = [
                r for r in records if r["train_size"] == size and r["method"] == method
            ]
            summary.append(
                {
                    "train_size": size,
                    "method": method,
                    "mean_accuracy": float(np.mean([r["accuracy"] for r in rr])),
                    "seed_sd": float(np.std([r["accuracy"] for r in rr], ddof=1)),
                    "old50_accuracy": float(np.mean([r["old50_accuracy"] for r in rr])),
                    "new250_accuracy": float(
                        np.mean([r["new250_accuracy"] for r in rr])
                    ),
                    "seed42_accuracy": rr[0]["accuracy"],
                    "seed43_accuracy": rr[1]["accuracy"],
                    "seed44_accuracy": rr[2]["accuracy"],
                    "parameters": rr[0]["parameters"],
                    "val_queries": 300,
                }
            )
    save_csv(HERE / "summary.csv", summary)
    write(HERE / "summary.json", summary)
    apps = sorted({r["app"] for r in original})
    rng = np.random.default_rng(20261112)
    groups = [[j for j, i in enumerate(ids) if ref[i]["app"] == app] for app in apps]
    draws = rng.integers(0, len(apps), size=(5000, len(apps)))
    intervals = []
    paired = []

    def ci(name, diff):
        # Average the paired difference per query across the three trained seeds.
        means = np.mean(np.asarray(diff), axis=0)
        sums = np.asarray([means[ii].sum() for ii in groups])
        n = np.asarray([len(ii) for ii in groups])
        sample = sums[draws].sum(1) / n[draws].sum(1)
        lo, hi = np.quantile(sample, [0.025, 0.975])
        intervals.append(
            {
                "comparison": name,
                "mean_delta": float(means.mean()),
                "app_cluster_95_low": float(lo),
                "app_cluster_95_high": float(hi),
                "apps": len(apps),
                "queries": 300,
                "trained_seeds": 3,
                "interpretation": "descriptive repeated-development interval conditional on these trained models",
            }
        )

    for size in sizes:
        for before, after in [
            ("crop", "crop_adapter"),
            ("crop", "ocr_layout_attention"),
            ("crop_adapter", "ocr_layout_attention"),
        ]:
            differences = []
            for seed in seeds:
                a = preds[size, before, seed]
                b = preds[size, after, seed]
                d = [b[i] - a[i] for i in ids]
                differences.append(d)
                paired.append(
                    {
                        "train_size": size,
                        "before": before,
                        "after": after,
                        "seed": seed,
                        "n": 300,
                        "delta": sum(d) / 300,
                        "wrong_to_correct": sum(x == 1 for x in d),
                        "correct_to_wrong": sum(x == -1 for x in d),
                    }
                )
            ci(f"n{size}: {after} minus {before}", differences)
    for method in methods:
        ci(
            f"{method}: n2000 minus n200",
            [
                [preds[2000, method, s][i] - preds[200, method, s][i] for i in ids]
                for s in seeds
            ],
        )
    ci(
        "context-vs-capacity benefit: n2000 minus n200",
        [
            [
                preds[2000, "ocr_layout_attention", s][i]
                - preds[2000, "crop_adapter", s][i]
                - preds[200, "ocr_layout_attention", s][i]
                + preds[200, "crop_adapter", s][i]
                for i in ids
            ]
            for s in seeds
        ],
    )
    save_csv(HERE / "paired_comparisons.csv", paired)
    save_csv(HERE / "paired_app_intervals.csv", intervals)
    context_off = []
    for size in sizes:
        for seed in seeds:
            run = HERE / f"runs/n{size}/ocr_layout_attention_seed{seed}"
            a = read(run / "metrics.json")
            b = read(run / "context_off_metrics.json")
            context_off.append(
                {
                    "train_size": size,
                    "seed": seed,
                    "accuracy": a["accuracy"],
                    "context_off_accuracy": b["accuracy"],
                    "old50_accuracy": a["old50_accuracy"],
                    "old50_context_off_accuracy": b["old50_accuracy"],
                }
            )
    save_csv(HERE / "context_off.csv", context_off)


if __name__ == "__main__":
    main()
