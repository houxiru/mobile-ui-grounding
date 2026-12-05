"""Audit all trained runs and emit descriptive development comparisons."""

import csv

import numpy as np

from experiments.context.settings import (
    HERE,
    PROTOCOL,
    SOURCE,
    read,
    save_csv,
    sha,
    write,
)


def csvread(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def main():
    manifests = read(SOURCE / "data/val.json")
    refs = {r["id"]: r for r in manifests}
    ids = sorted(refs)
    records, summary, predictions = [], [], {}
    initial_base = {s: set() for s in PROTOCOL["seeds"]}
    for method in ["parent_crop"] + PROTOCOL["methods"]:
        for seed in PROTOCOL["seeds"]:
            parent = method == "parent_crop"
            run = (
                SOURCE / f"runs/n2000/crop_seed{seed}"
                if parent
                else HERE / f"runs/{method}_seed{seed}"
            )
            metric = read(run / "metrics.json")
            pred = csvread(run / "predictions.csv")
            assert len(pred) == 300 and {p["id"] for p in pred} == set(refs)
            assert all(
                int(p["target"]) == refs[p["id"]]["target"]
                and int(p["n_candidates"]) == len(refs[p["id"]]["boxes"])
                for p in pred
            )
            assert (
                abs(np.mean([int(p["correct"]) for p in pred]) - metric["accuracy"])
                < 1e-12
            )
            predictions[method, seed] = {p["id"]: p for p in pred}
            fixed = metric if parent else read(run / "fixed_epoch10_metrics.json")
            off = metric if parent else read(run / "context_off_metrics.json")
            records.append(
                {
                    "method": method,
                    "seed": seed,
                    "accuracy": metric["accuracy"],
                    "mrr": metric["mrr"],
                    "loss": metric["loss"],
                    "best_epoch": metric["best_epoch"],
                    "fixed_epoch10_accuracy": None if parent else fixed["accuracy"],
                    "context_off_accuracy": off["accuracy"],
                    "parameters": metric["parameters"],
                    "trainable_parameters": metric.get(
                        "trainable_parameters", metric["parameters"]
                    ),
                }
            )
            if not parent:
                config, complete = read(run / "config.json"), read(
                    run / "complete.json"
                )
                assert complete["complete"] and complete["parent_unchanged"]
                assert config["val_sha256"] == sha(SOURCE / "data/val.json")
                history = csvread(run / "history.csv")
                assert len(history) == PROTOCOL["epochs"]
                top = max(float(h["val_accuracy"]) for h in history)
                assert metric["best_epoch"] == next(
                    int(h["epoch"]) for h in history if float(h["val_accuracy"]) == top
                )
                initial_base[seed].add(config["initial_base_hash"])
                if method.startswith("frozen_"):
                    assert complete["base_unchanged"]
                    assert (
                        abs(
                            off["accuracy"]
                            - read(run / "epoch_zero_metrics.json")["accuracy"]
                        )
                        < 1e-12
                    )
        rr = [r for r in records if r["method"] == method]
        summary.append(
            {
                "method": method,
                "mean_accuracy": float(np.mean([r["accuracy"] for r in rr])),
                "seed_sd": float(np.std([r["accuracy"] for r in rr], ddof=1)),
                "seed42": rr[0]["accuracy"],
                "seed43": rr[1]["accuracy"],
                "seed44": rr[2]["accuracy"],
                "fixed_epoch10_accuracy": (
                    None
                    if method == "parent_crop"
                    else float(np.mean([r["fixed_epoch10_accuracy"] for r in rr]))
                ),
                "context_off_accuracy": float(
                    np.mean([r["context_off_accuracy"] for r in rr])
                ),
                "parameters": rr[0]["parameters"],
                "trainable_parameters": rr[0]["trainable_parameters"],
            }
        )
    assert all(len(v) == 1 for v in initial_base.values())
    save_csv(HERE / "per_run_metrics.csv", records)
    save_csv(HERE / "summary.csv", summary)
    write(HERE / "summary.json", summary)
    contrasts = [
        ("joint_capacity", "joint_ocr"),
        ("frozen_capacity", "frozen_ocr"),
        ("joint_ocr", "frozen_ocr"),
        ("frozen_aligned_geometry", "frozen_aligned_text"),
        ("parent_crop", "frozen_aligned_text"),
        ("parent_crop", "frozen_ocr"),
        ("parent_crop", "frozen_capacity"),
    ]
    apps = sorted({r["app"] for r in manifests})
    groups = [[i for i, k in enumerate(ids) if refs[k]["app"] == a] for a in apps]
    rng = np.random.default_rng(20261203)
    draws = rng.integers(0, len(apps), size=(5000, len(apps)))
    paired, intervals, strata_metrics, example_rows = [], [], [], []
    strata = {r["id"]: r for r in csvread(HERE / "diagnostic_strata.csv")}
    categories = [
        "all",
        "spatial_relation",
        "ocr_lexical_overlap",
        "numeric_query",
        "appearance_query",
        "many_candidates",
    ]
    for before, after in contrasts:
        diff = []
        for seed in PROTOCOL["seeds"]:
            a, b = predictions[before, seed], predictions[after, seed]
            d = np.asarray([int(b[i]["correct"]) - int(a[i]["correct"]) for i in ids])
            diff.append(d)
            paired.append(
                {
                    "before": before,
                    "after": after,
                    "seed": seed,
                    "delta": float(d.mean()),
                    "wrong_to_correct": int((d == 1).sum()),
                    "correct_to_wrong": int((d == -1).sum()),
                    "queries": 300,
                }
            )
            for i in ids:
                if a[i]["correct"] != b[i]["correct"]:
                    example_rows.append(
                        {
                            "before": before,
                            "after": after,
                            "seed": seed,
                            "id": i,
                            "query": refs[i]["query"],
                            "screen": refs[i]["screen"],
                            "target": refs[i]["target"],
                            "before_prediction": a[i]["prediction"],
                            "after_prediction": b[i]["prediction"],
                            "change": "helped" if b[i]["correct"] == "1" else "hurt",
                        }
                    )
        mean_diff = np.mean(diff, axis=0)
        sums = np.asarray([mean_diff[g].sum() for g in groups])
        sizes = np.asarray([len(g) for g in groups])
        draws_mean = sums[draws].sum(1) / sizes[draws].sum(1)
        lo, hi = np.quantile(draws_mean, [0.025, 0.975])
        intervals.append(
            {
                "before": before,
                "after": after,
                "mean_delta": float(mean_diff.mean()),
                "app_cluster_95_low": float(lo),
                "app_cluster_95_high": float(hi),
                "apps": len(apps),
                "queries": 300,
                "interpretation": "descriptive, repeated-development, conditional on three trained seeds; not a confirmatory test",
            }
        )
        for category in categories:
            selected = [
                i for i in ids if category == "all" or strata[i][category] == "1"
            ]
            if not selected:
                continue
            accuracy = {
                m: np.mean(
                    [
                        int(predictions[m, s][i]["correct"])
                        for s in PROTOCOL["seeds"]
                        for i in selected
                    ]
                )
                for m in [before, after]
            }
            strata_metrics.append(
                {
                    "before": before,
                    "after": after,
                    "stratum": category,
                    "queries": len(selected),
                    "before_accuracy": float(accuracy[before]),
                    "after_accuracy": float(accuracy[after]),
                    "delta": float(accuracy[after] - accuracy[before]),
                }
            )
    save_csv(HERE / "paired_comparisons.csv", paired)
    save_csv(HERE / "paired_app_intervals.csv", intervals)
    save_csv(HERE / "strata_metrics.csv", strata_metrics)
    save_csv(HERE / "all_helped_hurt_examples.csv", example_rows)
    write(
        HERE / "validation.json",
        {
            "all_18_runs_complete": True,
            "same_300_development_queries": True,
            "same_original_candidates": True,
            "common_parent_per_seed": True,
            "frozen_base_verified_unchanged": True,
            "checkpoint_selection_verified": True,
            "test_split_used": False,
        },
    )
    print("method,mean_accuracy,seed_sd,fixed_epoch10_accuracy")
    for r in summary:
        print(
            r["method"],
            r["mean_accuracy"],
            r["seed_sd"],
            r["fixed_epoch10_accuracy"],
            sep=",",
        )


if __name__ == "__main__":
    main()
