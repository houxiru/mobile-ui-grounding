"""Freeze the preselected comparison, then evaluate each locked checkpoint once."""

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from experiments.context.features import query_flags
from experiments.context.models import ContinuationRanker
from experiments.context.train import evaluate
from experiments.evaluation.settings import (
    EXPLORATION,
    METHODS,
    OUT,
    SEEDS,
    SOURCE,
    TEST,
    checkpoint,
    read,
    save_csv,
    sha,
    write,
)
from grounding.attention import ContextRanker
from grounding.model import geometry
from grounding.paths import ROOT


def stamp():
    return datetime.now(timezone.utc).isoformat()


def freeze():
    files = [
        TEST,
        SOURCE / "protocol.json",
        SOURCE / "data/train_2000.json",
        SOURCE / "data/val.json",
        EXPLORATION / "protocol.json",
        EXPLORATION / "lexical_statistics.json",
        EXPLORATION / "diagnostic_strata_rules.json",
    ]
    files += sorted((ROOT / "grounding").rglob("*.py"))
    files += sorted((ROOT / "experiments").rglob("*.py"))
    files += sorted((ROOT / "configs").glob("*.json"))
    files.append(ROOT / "reproduce.py")
    from easyocr.config import MODULE_PATH
    from huggingface_hub import snapshot_download

    weights = read(ROOT / "configs/ocr.json")["weights_sha256"]
    for name, expected_hash in weights.items():
        path = Path(MODULE_PATH) / "model" / name
        if sha(path) != expected_hash:
            raise ValueError(f"Unexpected EasyOCR weights: {path}")
        files.append(path)
    cfg = read(SOURCE / "protocol.json")
    snapshot = Path(
        snapshot_download(
            cfg["clip"], revision=cfg["clip_revision"], local_files_only=True
        )
    )
    files += [p for p in snapshot.iterdir() if p.is_file()]
    chosen = []
    for method in METHODS:
        for seed in SEEDS:
            p = checkpoint(method, seed)
            assert sha(p) == read(p.parent / "complete.json")["checkpoint_sha256"]
            files += [p, p.parent / "config.json", p.parent / "best_epoch.json"]
            chosen.append(
                dict(
                    method=method,
                    seed=seed,
                    epoch=read(p.parent / "best_epoch.json")["epoch"],
                    checkpoint=str(p),
                )
            )
    lock = dict(
        locked_at=stamp(),
        models=chosen,
        primary="target-index top-1, full text minus matched geometry",
        reference="parent_crop",
        secondary=["MRR", "click-center accuracy"],
        seeds=SEEDS,
        queries=1540,
        aggregation="query-weighted mean over three seeds; paired app-cluster percentile interval, 5000 draws, seed 20261203",
        data="original candidates, custom app-disjoint reserved partition; train-only IDF",
        diagnostics=read(EXPLORATION / "diagnostic_strata_rules.json"),
        local_ablation="development only",
        decision="Score all nine fixed checkpoints once; report all outcomes; no model selection or tuning on test.",
        files={str(p): sha(p) for p in files},
    )
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "test_lock.json").open("x") as f:
        json.dump(lock, f, indent=2)
    print("Locked", len(chosen), "checkpoints", flush=True)


def strata(r, x):
    q = query_flags(r["query"])
    appearance = re.search(
        r"\b(red|green|blue|yellow|black|white|gray|grey|orange|purple|pink|circle|circular|square|round|triangle|rectangular)\b",
        r["query"].lower(),
    )
    return {
        "spatial_relation": bool(q[:5].any()),
        "ocr_lexical_overlap": bool((x["evidence"][..., 1] > 0).any()),
        "numeric_query": bool(q[6]),
        "appearance_query": bool(appearance),
        "many_candidates": len(r["boxes"]) >= 20,
    }


def load_reserved():
    rows = read(TEST)
    audit = read(OUT / "split_audit.json")
    manifest = read(OUT / "feature_manifest.json")
    assert manifest["queries"] == audit["queries"] == len(rows) == 1540
    assert manifest["manifest_sha256"] == audit["manifest_sha256"] == sha(TEST)
    assert set(manifest["screens"]) == {r["screen"] for r in rows}
    cache = {}
    for s, checksum in manifest["screens"].items():
        p = OUT / f"features/{s}.pt"
        assert (
            sha(p) == checksum
            and read(OUT / f"ocr/{s}.json")["image_sha256"] == audit["images"][s]
        )
        values = torch.load(p, weights_only=True)
        assert not set(cache).intersection(values)
        cache.update(values)
    assert set(cache) == {r["id"] for r in rows}
    samples = [(r, cache[r["id"]]) for r in rows]
    for r, x in samples:
        n = len(r["boxes"])
        assert torch.equal(geometry(r["boxes"]), x["position"]) and x[
            "evidence"
        ].shape == (n, 12, 32)
        assert (
            x["crop"].shape == (n, 512)
            and x["ocr_mask"].shape == (n, 12)
            and x["query"].shape == (1, 512)
        )
        assert all(torch.isfinite(v).all() for v in x.values())
    return samples


def summarize(metrics, preds, examples, folder):
    stats = []
    for m in METHODS:
        per = [row for row in metrics if row["method"] == m]
        row = {"method": m}
        for key in ("accuracy", "mrr", "click_accuracy"):
            values = [r[key] for r in per]
            row[key] = np.mean(values)
            row[key + "_seed_sd"] = np.std(values, ddof=1)
        stats.append(row)
    save_csv(folder / "summary.csv", stats)
    apps = np.array([r["app"] for r, x in examples])
    names, index = np.unique(apps, return_inverse=True)
    sizes = np.bincount(index)
    draws = np.random.default_rng(20261203).integers(
        len(names), size=(5000, len(names))
    )
    full = METHODS[-1]
    intervals = []
    changes = []
    groups = []
    masks = [strata(r, x) for r, x in examples]
    for control in METHODS[:-1]:
        diffs = []
        for seed in SEEDS:
            a, b = preds[control, seed], preds[full, seed]
            d = np.array(
                [y["correct"] - x["correct"] for x, y in zip(a, b, strict=True)]
            )
            diffs.append(d)
            for i in np.flatnonzero(d):
                changes.append(
                    dict(
                        control=control,
                        seed=seed,
                        change="helped" if d[i] == 1 else "hurt",
                        before=a[i]["prediction"],
                        **b[i],
                    )
                )
        delta = np.mean(diffs, axis=0)
        totals = np.bincount(index, weights=delta)
        lo, hi = np.quantile(totals[draws].sum(1) / sizes[draws].sum(1), [0.025, 0.975])
        intervals.append(
            dict(
                control=control,
                method=full,
                mean_delta=delta.mean(),
                low95=lo,
                high95=hi,
                apps=len(names),
                queries=len(delta),
            )
        )
        for key in masks[0]:
            sel = np.array([m[key] for m in masks])
            groups.append(
                dict(
                    control=control,
                    method=full,
                    stratum=key,
                    queries=int(sel.sum()),
                    delta=delta[sel].mean() if sel.any() else None,
                )
            )
    save_csv(folder / "paired_app_intervals.csv", intervals)
    save_csv(folder / "helped_hurt.csv", changes)
    save_csv(folder / "strata.csv", groups)


def score():
    lock = read(OUT / "test_lock.json")
    assert all(sha(p) == h for p, h in lock["files"].items())
    assert (OUT / "dev_preprocessing_check.json").is_file()
    samples = load_reserved()
    folder = OUT / "test_results"
    folder.mkdir(exist_ok=False)
    write(
        folder / "started.json",
        dict(
            time=stamp(),
            lock_sha256=sha(OUT / "test_lock.json"),
            features_sha256=sha(OUT / "feature_manifest.json"),
        ),
    )
    metrics, preds = [], {}
    for item in lock["models"]:
        m, seed = item["method"], item["seed"]
        parent = torch.load(checkpoint("parent_crop", seed), weights_only=True)
        model = (
            ContextRanker("crop")
            if m == "parent_crop"
            else ContinuationRanker(m, seed, parent)
        )
        model.load_state_dict(
            torch.load(item["checkpoint"], weights_only=True), strict=True
        )
        result, rows = evaluate(model.cuda(), samples)
        assert all(
            r["id"] == src["id"] for r, (src, _) in zip(rows, samples, strict=True)
        )
        metrics.append(dict(method=m, seed=seed, **result))
        preds[m, seed] = rows
        save_csv(folder / f"{m}_seed{seed}.csv", rows)
    save_csv(folder / "per_run.csv", metrics)
    summarize(metrics, preds, samples, folder)
    write(
        folder / "complete.json",
        dict(
            time=stamp(),
            evaluations=len(metrics),
            queries=len(samples),
            lock_sha256=sha(OUT / "test_lock.json"),
        ),
    )
    print("All nine locked evaluations complete.", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("lock", "score"))
    action = parser.parse_args().action
    if action == "lock":
        freeze()
    else:
        score()
