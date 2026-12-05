"""One-parameter OCR rescoring of fixed crop checkpoints."""

import csv
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from grounding.paths import ARTIFACTS
from grounding.paths import CONTEXT as PRIOR

OUT = ARTIFACTS / "lexical"
from experiments.context.inputs import load
from experiments.context.settings import SOURCE, save_csv, sha, write
from experiments.context.train import evaluate, to_device
from grounding.attention import ContextRanker

SEEDS = (42, 43, 44)
METHODS = ("crop", "lexical", "full")
DISTANCE_SCALE = (
    0.1  # normalized coordinates, as in aligned_features.relation_compatibility
)


def lexical_score(x):
    e = x["evidence"]
    overlap = e[..., 1]  # train-IDF-weighted fraction of query content words present
    distance = torch.linalg.vector_norm(e[..., 8:10], dim=-1)
    center_inside = e[..., 21].bool()
    weight = torch.where(center_inside, 1.0, torch.exp(-distance / DISTANCE_SCALE))
    return (overlap * weight).masked_fill(~x["ocr_mask"], 0.0).amax(dim=-1)


class LexicalRanker(nn.Module):
    def __init__(self, crop):
        super().__init__()
        self.crop = crop
        self.weight = 0.0

    def forward(self, x):
        return self.crop(x) + self.weight * lexical_score(x)


@torch.inference_mode()
def fit(crop, examples):
    """Solve convex one-variable per-query cross-entropy over nonnegative weights."""
    base, features, targets = [], [], []
    for row, x in examples:
        base.append(crop(to_device(x)).cpu().double())
        features.append(lexical_score(x).double())
        targets.append(row["target"])
    base = pad_sequence(base, batch_first=True, padding_value=-torch.inf)
    features = pad_sequence(features, batch_first=True)
    target = torch.tensor(targets)
    correct_feature = features[torch.arange(len(target)), target]

    def gradient(w):
        p = (base + w * features).softmax(dim=1)
        return ((p * features).sum(dim=1) - correct_feature).mean().item()

    lo, hi = 0.0, 1.0
    if gradient(lo) < 0:
        while gradient(hi) < 0:
            hi *= 2
            if hi > 1e8:
                raise RuntimeError("Could not bracket a finite optimum")
        for _ in range(55):
            mid = (hi + lo) / 2
            if gradient(mid) < 0:
                lo = mid
            else:
                hi = mid
        weight = (hi + lo) / 2
    else:
        weight = 0.0

    def loss(w):
        return nn.functional.cross_entropy(base + w * features, target).item()

    assert loss(weight) <= loss(0) + 1e-12
    assert abs(gradient(weight)) < 1e-9 or (weight == 0.0 and gradient(0) >= 0.0)
    return dict(weight=weight, train_loss=loss(weight), parent_train_loss=loss(0))


def predictions(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def aggregate(arr):
    return {
        "accuracy": float(np.mean([int(r["correct"]) for r in arr])),
        "mrr": float(np.mean([1 / int(r["rank"]) for r in arr])),
    }


def paired(pred, rows):
    apps, index = np.unique([r["app"] for r, _ in rows], return_inverse=True)
    sizes = np.bincount(index)
    draw = np.random.default_rng(20261203).integers(len(apps), size=(5000, len(apps)))
    summaries, changes = [], []
    for first, second in [("crop", "lexical"), ("lexical", "full")]:
        differences = []
        for seed in SEEDS:
            diff = []
            for a, b in zip(pred[first, seed], pred[second, seed], strict=True):
                delta = int(b["correct"]) - int(a["correct"])
                diff.append(delta)
                if delta:
                    changes.append(
                        dict(
                            before=first,
                            after=second,
                            seed=seed,
                            id=b["id"],
                            query=b["query"],
                            screen=b["screen"],
                            target=b["target"],
                            first_prediction=a["prediction"],
                            second_prediction=b["prediction"],
                            change="helped" if delta > 0 else "hurt",
                        )
                    )
            differences.append(diff)
        per_query = np.mean(differences, axis=0)
        sums = np.bincount(index, weights=per_query)
        lower, upper = np.quantile(
            sums[draw].sum(1) / sizes[draw].sum(1), [0.025, 0.975]
        )
        summaries.append(
            dict(
                before=first,
                after=second,
                delta=per_query.mean(),
                low95=lower,
                high95=upper,
                apps=len(apps),
                queries=len(rows),
            )
        )
    save_csv(OUT / "paired_app_intervals.csv", summaries)
    save_csv(OUT / "changed_predictions.csv", changes)
    return summaries


def main():
    torch.set_num_threads(2)
    checkpoints = {s: SOURCE / f"runs/n2000/crop_seed{s}/best.pt" for s in SEEDS}
    write(
        OUT / "protocol.json",
        dict(
            method="crop logits + nonnegative scalar * maximum distance-weighted lexical overlap",
            geometry="weight 1 when OCR center inside; otherwise exp(-center_distance/0.1) in normalized screen coordinates",
            match="existing train-only IDF, existing stopwords and 12-slot retrieval; zero on no match",
            fit="minimize mean cross-entropy on 2000 training queries independently for each previously selected crop checkpoint",
            dev="300 shared development queries, no scalar reselection",
            seeds=SEEDS,
            test_used=False,
            source_sha256=sha(Path(__file__)),
            checkpoint_sha256={s: sha(p) for s, p in checkpoints.items()},
            lexical_statistics_sha256=sha(PRIOR / "lexical_statistics.json"),
            train_sha256=sha(SOURCE / "data/train_2000.json"),
            dev_sha256=sha(SOURCE / "data/val.json"),
        ),
    )
    train = load("train", "frozen_aligned_text")
    assert len(train) == len({r["id"] for r, x in train}) == 2000
    train_apps = {r["app"] for r, x in train}
    models = {}
    fit_rows = []
    for seed, path in checkpoints.items():
        crop = ContextRanker("crop").cuda().eval()
        crop.load_state_dict(torch.load(path, weights_only=True))
        crop.requires_grad_(False)
        result = fit(crop, train)
        model = LexicalRanker(crop).cuda().eval()
        model.weight = result["weight"]
        models[seed] = model
        fit_rows.append(dict(seed=seed, **result))
    save_csv(OUT / "train_fits.csv", fit_rows)
    del train
    dev = load("val", "frozen_aligned_text")
    assert len(dev) == len({r["id"] for r, x in dev}) == 300 and train_apps.isdisjoint(
        r["app"] for r, x in dev
    )
    pred = {}
    per_run = []
    for seed, model in models.items():
        crop = predictions(checkpoints[seed].parent / "predictions.csv")
        _, reproduced = evaluate(model.crop, dev)
        _, proposed = evaluate(model, dev)
        full = predictions(
            PRIOR / f"runs/frozen_aligned_text_seed{seed}/predictions.csv"
        )
        for (r, x), a, b, c, d in zip(
            dev, crop, reproduced, proposed, full, strict=True
        ):
            assert all(
                v["id"] == r["id"]
                and int(v["target"]) == r["target"]
                and int(v["n_candidates"]) == len(r["boxes"])
                for v in [a, b, c, d]
            )
            assert (
                int(a["prediction"]) == b["prediction"] and int(a["rank"]) == b["rank"]
            )
            if not lexical_score(x).any():
                assert (b["prediction"], b["rank"]) == (c["prediction"], c["rank"])
        save_csv(OUT / f"lexical_seed{seed}_predictions.csv", proposed)
        for method, rows in zip(METHODS, [crop, proposed, full], strict=True):
            pred[method, seed] = rows
            per_run.append(dict(method=method, seed=seed, **aggregate(rows)))
    save_csv(OUT / "per_run.csv", per_run)
    intervals = paired(pred, dev)
    summary = []
    for m in METHODS:
        metrics = [r for r in per_run if r["method"] == m]
        summary.append(
            dict(
                method=m,
                accuracy=np.mean([r["accuracy"] for r in metrics]),
                seed_sd=np.std([r["accuracy"] for r in metrics], ddof=1),
                mrr=np.mean([r["mrr"] for r in metrics]),
            )
        )
    save_csv(OUT / "summary.csv", summary)
    print(summary, intervals, flush=True)


if __name__ == "__main__":
    main()
