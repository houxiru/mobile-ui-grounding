"""v3 geometry diagnostics, target-preserving train pairs, and exact v2 control repair."""

import argparse
import random
from pathlib import Path

from experiments.proposals.robust_data import (
    digest,
    moved,
    positive,
    read,
    valid_box,
    variant,
    write,
)

GEOMETRY = ["clean", "jitter", "resize", "duplicate", "geometry_mixed"]
RELIABILITY = ["clean", "drop", "mixed", "mixed_strong"]


def geometry_mix(boxes, rng):
    out = []
    for b in boxes:
        c = moved(b, rng, 0.12, 0.22)
        if not valid_box(c):
            raise ValueError("Invalid perturbed box")
        out.append(c)
        if rng.random() < 0.3:
            out.append(c[:])
    return out


def view(boxes, target):
    return {"boxes": boxes, "positive": positive(boxes, target)}


def generate(source, out, limit, split):
    rows = read(source)
    # v2 manifests already contain selected query ids; do not resample them.
    if rows and "variants" not in rows[0]:
        rows = sorted(rows, key=lambda r: digest(["pilot-v2", r["id"]]))
    if limit:
        rows = rows[:limit]
    result = []
    uncovered = []
    for r in rows:
        boxes = r["variants"]["clean"]["boxes"] if "variants" in r else r["boxes"]
        target = r["target_box"] if "variants" in r else boxes[r["target"]]
        item = {k: r[k] for k in ["id", "screen", "app", "query"]}
        item["target_box"] = target
        vs = {"clean": view(boxes, target)}
        names = (
            ["pair_a", "pair_b"] if split == "train" else GEOMETRY[1:] + RELIABILITY[1:]
        )
        for name in names:
            rng = random.Random(int(digest([3, split, r["id"], name])[:16], 16))
            if name in ["pair_a", "pair_b", "geometry_mixed"]:
                bb = geometry_mix(boxes, rng)
            else:
                bb = variant(
                    boxes,
                    "mixed" if name == "mixed_strong" else name,
                    rng,
                    name == "mixed_strong",
                )
            vs[name] = view(bb, target)
        item["variants"] = vs
        result.append(item)
        if split == "train" and not all(any(v["positive"]) for v in vs.values()):
            uncovered.append(r["id"])
    # Construction changes all boxes without consulting target labels. Assert coverage,
    # rather than quietly rescue or filter failed training pairs.
    if uncovered:
        raise ValueError(
            f"Target-preserving training assumption failed for {len(uncovered)} records: {uncovered[:5]}"
        )
    write(out, result)
    return result


def build(a):
    out = Path(a.out)
    if out.exists() and any(out.glob("*.json")):
        raise FileExistsError(
            "Use a new v3 output folder; do not overwrite prior manifests."
        )
    tr = generate(a.train, out / "train.json", a.max_train, "train")
    va = generate(a.val, out / "val.json", a.max_val, "val")
    assert not ({r["app"] for r in tr} & {r["app"] for r in va})
    selection = [dict(r, variants={n: r["variants"][n] for n in GEOMETRY}) for r in va]
    write(out / "val_geometry.json", selection)
    reliability = [
        dict(r, variants={n: r["variants"][n] for n in RELIABILITY}) for r in va
    ]
    write(out / "val_reliability.json", reliability)
    write(
        out / "audit.json",
        {
            "version": 3,
            "source_train_sha256": digest(read(a.train)),
            "source_val_sha256": digest(read(a.val)),
            "train_queries": len(tr),
            "val_queries": len(va),
            "train_all_views_covered": True,
            "geometry_conditions": GEOMETRY,
            "reliability_conditions": RELIABILITY,
            "val_coverage": {
                n: sum(any(r["variants"][n]["positive"]) for r in va) / len(va)
                for n in va[0]["variants"]
            },
            "selection_rule": "Best validation macro click accuracy over geometry conditions only; missing-target stress excluded",
        },
    )
    print((out / "audit.json").read_text())


def repair(a):
    rows = read(a.manifest)
    result = []
    for r in rows:
        boxes = r["variants"]["clean"]["boxes"]
        vs = {k: dict(v) for k, v in r["variants"].items()}
        for name in ["duplicate", "drop"]:
            if name not in vs:
                continue
            rng = random.Random(int(digest([2, "val", r["id"], name])[:16], 16))
            bb = variant(boxes, name, rng)
            vs[name] = view(bb, r["target_box"])
        result.append(dict(r, variants=vs))
    out = Path(a.out)
    if out.exists():
        raise FileExistsError(out)
    write(out, result)
    write(
        out.with_suffix(".repair.json"),
        {
            "source_sha256": digest(rows),
            "repaired_sha256": digest(result),
            "changed_conditions": ["duplicate", "drop"],
            "rng_seed_policy": "v2 unchanged",
            "purpose": "Frozen-checkpoint diagnostic only; no reselection of best epoch",
        },
    )
    print("Repaired", len(rows), "queries; only duplicate/drop conditions changed.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--train", required=True)
    b.add_argument("--val", required=True)
    b.add_argument("--out", default="robust_data_v3")
    b.add_argument("--max-train", type=int, default=200)
    b.add_argument("--max-val", type=int, default=50)
    r = sub.add_parser("repair")
    r.add_argument("--manifest", required=True)
    r.add_argument("--out", required=True)
    a = p.parse_args()
    build(a) if a.cmd == "build" else repair(a)
