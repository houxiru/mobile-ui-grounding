"""Deterministic proposal variants. Target annotations are labels, never model features."""

import argparse
import hashlib
import json
import math
import random
from pathlib import Path

VERSION = 2


def digest(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, obj):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2))


def valid_box(b):
    return (
        len(b) == 4
        and all(math.isfinite(v) and 0 <= v <= 1 for v in b)
        and b[0] < b[2]
        and b[1] < b[3]
    )


def centers(boxes):
    return [[(b[0] + b[2]) / 2, (b[1] + b[3]) / 2] for b in boxes]


def positive(boxes, target):
    return [
        target[0] <= x <= target[2] and target[1] <= y <= target[3]
        for x, y in centers(boxes)
    ]


def iou(a, b):
    inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0, min(a[3], b[3]) - max(a[1], b[1])
    )
    return inter / (
        (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-12
    )


def dedup_indices(boxes, threshold=0.9):
    # Geometry only, no target or model score. Smaller boxes first; deterministic ties.
    order = sorted(
        range(len(boxes)),
        key=lambda i: (
            (boxes[i][2] - boxes[i][0]) * (boxes[i][3] - boxes[i][1]),
            tuple(boxes[i]),
            i,
        ),
    )
    keep = []
    for i in order:
        if all(iou(boxes[i], boxes[j]) < threshold for j in keep):
            keep.append(i)
    return sorted(keep)


def moved(b, rng, shift=0, scale=0):
    x, y = centers([b])[0]
    w, h = b[2] - b[0], b[3] - b[1]
    x += rng.uniform(-shift, shift) * w
    y += rng.uniform(-shift, shift) * h
    w *= math.exp(rng.uniform(-scale, scale))
    h *= math.exp(rng.uniform(-scale, scale))
    # Consume the same RNG draws as v2, but preserve no-op coordinates exactly.
    if shift == 0 and scale == 0:
        return b[:]
    return [
        round(max(0, min(0.99999, x - w / 2)), 6),
        round(max(0, min(0.99999, y - h / 2)), 6),
        round(max(0.00001, min(1, x + w / 2)), 6),
        round(max(0.00001, min(1, y + h / 2)), 6),
    ]


def variant(boxes, kind, rng, strong=False):
    if kind == "clean":
        return [b[:] for b in boxes]
    out = []
    shift = 0.3 if strong else 0.12
    scale = 0.45 if strong else 0.22
    for b in boxes:
        if kind in ("drop", "mixed") and rng.random() < (0.3 if strong else 0.15):
            continue
        c = moved(
            b,
            rng,
            shift if kind in ("jitter", "mixed") else 0,
            scale if kind in ("resize", "mixed") else 0,
        )
        if not valid_box(c):
            continue
        out.append(c)
        if kind in ("duplicate", "mixed") and rng.random() < 0.3:
            d = b[:] if kind == "duplicate" else moved(c, rng, 0.04, 0.04)
            if valid_box(d):
                out.append(d)
    return out


def build(root, out, max_train, max_val):
    out = Path(out)
    if (out / "train.json").exists():
        raise FileExistsError(
            "Experiment manifests already exist; reuse them or choose a new --out."
        )
    source = {s: read(Path(root) / (s + ".json")) for s in ["train", "val"]}
    assert not ({r["app"] for r in source["train"]} & {r["app"] for r in source["val"]})
    audit = {
        "version": VERSION,
        "source_sha256": {s: digest(source[s]) for s in source},
        "train_uncovered_pairs": 0,
        "train_pairs": 0,
        "max_train": max_train,
        "max_val": max_val,
    }
    for split, limit in [("train", max_train), ("val", max_val)]:
        rows = sorted(source[split], key=lambda r: digest(["pilot-v2", r["id"]]))
        if limit:
            rows = rows[:limit]
        result = []
        for r in rows:
            target = r["boxes"][r["target"]]
            variants = {}
            kinds = (
                ["clean", "pair_a", "pair_b"]
                if split == "train"
                else [
                    "clean",
                    "jitter",
                    "resize",
                    "duplicate",
                    "drop",
                    "mixed",
                    "mixed_strong",
                ]
            )
            for name in kinds:
                rng = random.Random(
                    int(digest([VERSION, split, r["id"], name])[:16], 16)
                )
                kind = "mixed" if name in ["pair_a", "pair_b", "mixed_strong"] else name
                boxes = variant(r["boxes"], kind, rng, name == "mixed_strong")
                variants[name] = {"boxes": boxes, "positive": positive(boxes, target)}
            # No label-based rejection: keep every generated set, record coverage.
            item = {k: r[k] for k in ["id", "screen", "app", "query"]}
            item.update(target_box=target, variants=variants)
            result.append(item)
            if split == "train":
                audit["train_pairs"] += 1
                audit["train_uncovered_pairs"] += not all(
                    any(variants[n]["positive"]) for n in ["pair_a", "pair_b"]
                )
        write(out / (split + ".json"), result)
        audit[split] = {
            "queries": len(result),
            "screens": len({r["screen"] for r in result}),
            "apps": len({r["app"] for r in result}),
            "coverage": {
                n: sum(any(r["variants"][n]["positive"]) for r in result) / len(result)
                for n in kinds
            },
        }
    write(out / "audit.json", audit)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="data")
    p.add_argument("--out", default="robust_data")
    p.add_argument("--max-train", type=int, default=2000)
    p.add_argument("--max-val", type=int, default=300)
    a = p.parse_args()
    build(a.root, a.out, a.max_train, a.max_val)
