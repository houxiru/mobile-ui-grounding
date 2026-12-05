"""Exercise proposal perturbations, loss functions and evaluation on synthetic inputs."""

import subprocess
import sys
import tempfile
from pathlib import Path

import torch
from torch.nn import functional as F

from experiments.proposals.robust_cache import image_key, query_key
from experiments.proposals.robust_data import (
    dedup_indices,
    positive,
    read,
    variant,
    write,
)
from experiments.proposals.robust_train import (
    grounding_loss,
    js_divergence,
    spatial_distribution,
)


def run(script, *args):
    subprocess.run(
        [
            sys.executable,
            "-m",
            "experiments.proposals." + Path(script).stem,
            *map(str, args),
        ],
        check=True,
    )


def main():
    torch.set_num_threads(2)
    torch.manual_seed(1)
    import random

    from experiments.proposals.robust_data import moved

    precise = [0.123456789123, 0.234567891234, 0.456789123456, 0.567891234567]
    assert moved(precise, random.Random(1), 0, 0) == precise
    for seed in range(40):
        boxes = [precise, [0.6, 0.6, 0.8, 0.8]]
        assert all(b in boxes for b in variant(boxes, "duplicate", random.Random(seed)))
        assert all(b in boxes for b in variant(boxes, "drop", random.Random(seed)))
    b = [[0.1, 0.1, 0.3, 0.3], [0.6, 0.6, 0.8, 0.8]]
    assert positive(b, b[0]) == [True, False]
    assert dedup_indices([b[0], b[0], b[1]]) == [0, 2]
    s = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    l = grounding_loss(s, [True, False, True])
    l.backward()
    assert s.grad[0] < 0 and s.grad[1] > 0
    assert grounding_loss(torch.empty(0), []) is None
    assert grounding_loss(s, [False] * 3) is None
    p = spatial_distribution(torch.tensor([0.4, 0.6]), b)
    q = spatial_distribution(torch.tensor([0.2, 0.2, 0.6]), [b[0], b[0], b[1]])
    assert torch.allclose(p, q, atol=1e-7) and abs(float(js_divergence(p, q))) < 1e-6
    logits = torch.tensor([1.0, -1.0], requires_grad=True)
    js = js_divergence(
        spatial_distribution(logits.softmax(0), b),
        spatial_distribution(torch.tensor([0.2, 0.8]), b),
    )
    js.backward()
    assert logits.grad.abs().sum() > 0
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        raw = tmp / "raw"
        exp = tmp / "exp"
        cache = tmp / "cache"
        cache.mkdir()
        write(cache / "config.json", {"synthetic_test_only": True})
        for split in ["train", "val"]:
            rows = []
            for i in range(12):
                boxes = b + ([[0.1, 0.6, 0.3, 0.8]] if i % 2 else [])
                rows.append(
                    dict(
                        id=split + str(i),
                        screen=split + str(i),
                        app=split + str(i % 3),
                        query="select " + str(i % 2),
                        boxes=boxes,
                        target=i % 2,
                    )
                )
            write(raw / (split + ".json"), rows)
        from types import SimpleNamespace

        from experiments.proposals.v3_data import build

        build(
            SimpleNamespace(
                train=raw / "train.json",
                val=raw / "val.json",
                out=exp,
                max_train=0,
                max_val=0,
            )
        )
        for split in ["train", "val"]:
            rows = read(exp / (split + ".json"))
            if split == "val":
                rows[0]["variants"]["drop"] = {"boxes": [], "positive": []}
                write(exp / (split + ".json"), rows)
            for r in rows:
                q = F.normalize(torch.randn(512), dim=0)
                torch.save(q, cache / (query_key(r["query"]) + ".pt"))
                for v in r["variants"].values():
                    for box in v["boxes"]:
                        k = image_key(r["screen"], box)
                        if not (cache / (k + ".pt")).exists():
                            torch.save(
                                F.normalize(torch.randn(512), dim=0),
                                cache / (k + ".pt"),
                            )
        for method in ["clean", "augment", "consistency"]:
            run(
                "v3_train.py",
                "--train",
                exp / "train.json",
                "--val",
                exp / "val_geometry.json",
                "--cache",
                cache,
                "--output",
                tmp / "runs",
                "--method",
                method,
                "--epochs",
                2,
                "--batch",
                4,
            )
            m = read(tmp / "runs" / f"{method}_seed42/metrics.json")
            assert all(
                0 <= r["click_accuracy"] <= r["coverage"] <= 1 for r in m["variants"]
            )
            assert m["group"]["n"] == 12
        run(
            "v3_eval.py",
            "--manifest",
            exp / "val.json",
            "--cache",
            cache,
            "--run",
            tmp / "runs/clean_seed42",
            "--out",
            tmp / "external",
            "--dedup",
        )
        run("robust_report.py", "--runs", tmp / "runs")
        assert (tmp / "runs/comparison.png").exists()
        # With lambda=0, exact same pairs, initialization/order/dropout and updates as augmentation.
        run(
            "v3_train.py",
            "--train",
            exp / "train.json",
            "--val",
            exp / "val_geometry.json",
            "--cache",
            cache,
            "--output",
            tmp / "zero",
            "--method",
            "consistency",
            "--consistency-weight",
            0,
            "--epochs",
            2,
            "--batch",
            4,
        )
        aa = torch.load(tmp / "runs/augment_seed42/best.pt", weights_only=True)
        bb = torch.load(tmp / "zero/consistency_seed42/best.pt", weights_only=True)
        assert all(
            torch.equal(aa[k], bb[k]) for k in aa
        ), "Unmatched augmentation/control runs"
    print(
        "PASS: multi-positive gradients, empty proposals, duplicate kernels, JS gradients, app splits, full training/eval/export and lambda=0 matched-control test."
    )


if __name__ == "__main__":
    main()
