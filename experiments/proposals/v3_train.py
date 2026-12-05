"""Matched architecture/paired examples; proposal augmentation vs spatial consistency."""

import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from experiments.proposals.robust_cache import image_key, query_key
from experiments.proposals.robust_data import (
    centers,
    dedup_indices,
    digest,
    positive,
    read,
    write,
)
from grounding.model import Ranker, geometry


def load_examples(manifest, cache):
    cache = Path(cache)
    memo = {}

    def get(k):
        if k not in memo:
            memo[k] = torch.load(cache / (k + ".pt"), weights_only=True).float()
        return memo[k]

    rows = read(manifest)
    result = []
    for r in rows:
        q = get(query_key(r["query"])).reshape(1, -1)
        vs = {}
        for name, v in r["variants"].items():
            b = v["boxes"]
            c = (
                torch.stack([get(image_key(r["screen"], box)) for box in b])
                if b
                else torch.empty(0, 512)
            )
            assert v["positive"] == positive(
                b, r["target_box"]
            ), "Incorrect derived labels"
            vs[name] = {
                "crop": c,
                "context": torch.zeros_like(c),
                "query": q,
                "position": geometry(b) if b else torch.empty(0, 8),
                "similarity": torch.zeros(len(b), 1),
            }
        result.append((r, vs))
    if not result:
        raise ValueError("Empty manifest")
    return result


def device_input(x, device, indices=None):
    return {
        k: (v if k == "query" or indices is None else v[indices]).to(device)
        for k, v in x.items()
    }


def grounding_loss(logits, pos):
    mask = torch.as_tensor(pos, dtype=torch.bool, device=logits.device)
    if not len(pos) or not mask.any():
        return None
    return torch.logsumexp(logits, 0) - torch.logsumexp(logits[mask], 0)


def spatial_distribution(prob, boxes, grid=48, sigma=0.025):
    # Fixed normalized screen coordinates; each candidate kernel integrates to one.
    b = torch.as_tensor(boxes, dtype=prob.dtype, device=prob.device)
    c = (b[:, :2] + b[:, 2:]) / 2
    axis = (torch.arange(grid, device=prob.device, dtype=prob.dtype) + 0.5) / grid
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    xy = torch.stack([xx.flatten(), yy.flatten()], 1)
    kernel = (
        -(c[:, None, :] - xy[None, :, :]).square().sum(-1) / (2 * sigma * sigma)
    ).softmax(-1)
    return prob @ kernel


def js_divergence(p, q):
    p = p.clamp_min(1e-10)
    q = q.clamp_min(1e-10)
    p = p / p.sum()
    q = q / q.sum()
    m = (p + q) / 2
    return 0.5 * ((p * (p.log() - m.log())).sum() + (q * (q.log() - m.log())).sum())


def save_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


@torch.no_grad()
def evaluate(model, data, device, dedup=False, threshold=0.9):
    model.eval()
    predictions = []
    grouped = []
    for r, vs in data:
        per = []
        for name, x in vs.items():
            boxes = r["variants"][name]["boxes"]
            idx = dedup_indices(boxes, threshold) if dedup else list(range(len(boxes)))
            kept = [boxes[i] for i in idx]
            pos = positive(kept, r["target_box"])
            covered = any(pos)
            if kept:
                scores = model(device_input(x, device, idx))
                probs = scores.softmax(0)
                j = int(scores.argmax())
                pidx = idx[j]
                cx, cy = centers(kept)[j]
                correct = int(pos[j])
                confidence = float(probs[j])
                loss = grounding_loss(scores, pos)
                rank = next(
                    (
                        k + 1
                        for k, i in enumerate(scores.argsort(descending=True).tolist())
                        if pos[i]
                    ),
                    None,
                )
            else:
                pidx = -1
                cx = cy = None
                correct = 0
                confidence = 0.0
                loss = None
                rank = None
            row = dict(
                id=r["id"],
                screen=r["screen"],
                app=r["app"],
                query=r["query"],
                variant=name,
                n_candidates=len(kept),
                covered=int(covered),
                correct=correct,
                prediction=pidx,
                click_x=cx,
                click_y=cy,
                confidence=confidence,
                loss=float(loss) if loss is not None else "",
                reciprocal_rank=1 / rank if rank else 0.0,
            )
            per.append(row)
            predictions.append(row)
        covered_all = all(p["covered"] for p in per)
        clicks = [(p["click_x"], p["click_y"]) for p in per if p["click_x"] is not None]
        max_distance = (
            max(
                (
                    float(np.linalg.norm(np.array(a) - np.array(b)))
                    for a in clicks
                    for b in clicks
                ),
                default=0.0,
            )
            if len(clicks) == len(per)
            else None
        )
        grouped.append(
            dict(
                id=r["id"],
                app=r["app"],
                all_covered=int(covered_all),
                all_correct=int(all(p["correct"] for p in per)),
                correctness_changes=int(len({p["correct"] for p in per}) > 1),
                max_click_distance=max_distance,
                stable_within_3pct=int(
                    max_distance is not None and max_distance <= 0.03
                ),
            )
        )
    summary = []
    for name in dict.fromkeys(p["variant"] for p in predictions):
        ps = [p for p in predictions if p["variant"] == name]
        n = len(ps)
        covered = sum(p["covered"] for p in ps)
        correct = sum(p["correct"] for p in ps)
        summary.append(
            dict(
                variant=name,
                n=n,
                coverage=covered / n,
                click_accuracy=correct / n,
                accuracy_when_covered=correct / covered if covered else None,
                mrr=sum(p["reciprocal_rank"] for p in ps) / n,
                mean_candidates=sum(p["n_candidates"] for p in ps) / n,
            )
        )
    n = len(grouped)
    both = [g for g in grouped if g["all_covered"]]
    group = dict(
        n=n,
        all_variants_correct=sum(g["all_correct"] for g in grouped) / n,
        all_variants_covered=len(both) / n,
        all_correct_when_all_covered=(
            sum(g["all_correct"] for g in both) / len(both) if both else None
        ),
        correctness_change_rate=sum(g["correctness_changes"] for g in grouped) / n,
        click_stability_within_3pct=sum(g["stable_within_3pct"] for g in grouped) / n,
    )
    return summary, group, predictions, grouped


def main(a):
    if a.epochs < 1:
        raise ValueError("epochs must be positive")
    torch.set_num_threads(2)
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(a.output) / f"{a.method}_seed{a.seed}"
    if (out / "best.pt").exists():
        raise FileExistsError("Run exists. Choose a new --output to preserve results.")
    out.mkdir(parents=True, exist_ok=True)
    train = load_examples(a.train, a.cache)
    val = load_examples(a.val, a.cache)
    from experiments.proposals.v3_data import GEOMETRY

    if any(set(r["variants"]) != set(GEOMETRY) for r, _ in val):
        raise ValueError(
            "Use v3 val_geometry.json for checkpoint selection, not reliability/detector conditions."
        )
    assert not (
        {r["app"] for r, _ in train} & {r["app"] for r, _ in val}
    ), "App leakage"
    model = Ranker("crop").to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    config = vars(a) | {
        "device": device,
        "torch_version": str(torch.__version__),
        "train_sha256": digest(read(a.train)),
        "val_sha256": digest(read(a.val)),
        "cache_config": read(Path(a.cache) / "config.json"),
        "selection": "maximum macro accuracy over v3 geometry-only validation; ties earliest",
        "protocol_version": 3,
        "supervised_weights": [0.5, 0.25, 0.25],
        "consistency_dropout": "disabled for paired consistency forwards",
        "labels": "multiple positives by candidate center inside target",
        "trainable_parameters": sum(p.numel() for p in model.parameters()),
    }
    write(out / "config.json", config)
    history = []
    best = -1
    start = time.time()
    for epoch in range(1, a.epochs + 1):
        model.train()
        order = list(range(len(train)))
        random.Random(a.seed + epoch).shuffle(order)
        total_ce = total_js = 0.0
        used = skipped = 0
        for off in range(0, len(order), a.batch):
            opt.zero_grad()
            losses = []
            for i in order[off : off + a.batch]:
                r, vs = train[i]
                names = (
                    ["clean", "clean", "clean"]
                    if a.method == "clean"
                    else ["clean", "pair_a", "pair_b"]
                )
                outputs = []
                ces = []
                for name in names:
                    if not r["variants"][name]["boxes"]:
                        outputs.append(None)
                        ces.append(None)
                        continue
                    s = model(device_input(vs[name], device))
                    outputs.append(s)
                    ces.append(grounding_loss(s, r["variants"][name]["positive"]))
                if any(l is None for l in ces):
                    raise ValueError(
                        "v3 training requires all three views to retain a valid candidate. Regenerate using v3_data.py."
                    )
                ce = 0.5 * ces[0] + 0.25 * ces[1] + 0.25 * ces[2]
                # Consistency compares deterministic predictions, not independent dropout noise.
                # Compute the same extra forwards for every method, including lambda=0 control.
                model.eval()
                sa = model(device_input(vs[names[1]], device))
                sb = model(device_input(vs[names[2]], device))
                p = spatial_distribution(
                    sa.softmax(0), r["variants"][names[1]]["boxes"], a.grid, a.sigma
                )
                q = spatial_distribution(
                    sb.softmax(0), r["variants"][names[2]]["boxes"], a.grid, a.sigma
                )
                js = js_divergence(p, q)
                model.train()
                losses.append(
                    ce
                    + (
                        a.consistency_weight * js
                        if a.method == "consistency"
                        else 0 * js
                    )
                )
                total_ce += float(ce.detach())
                total_js += float(js.detach())
                used += 1
            if losses:
                loss = torch.stack(losses).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
        summary, group, _, _ = evaluate(model, val, device)
        selection = sum(s["click_accuracy"] for s in summary) / len(summary)
        row = dict(
            epoch=epoch,
            train_grounding_loss=total_ce / max(used, 1),
            train_js=total_js / max(used, 1),
            used_pairs=used,
            uncovered_pairs_skipped=skipped,
            val_macro_accuracy=selection,
            val_all_correct=group["all_variants_correct"],
            elapsed_seconds=time.time() - start,
        )
        history.append(row)
        save_csv(out / "history.csv", history)
        print(json.dumps(row), flush=True)
        if selection > best:
            best = selection
            torch.save(model.state_dict(), out / "best.pt")
            write(out / "best_epoch.json", {"epoch": epoch, "val_macro_accuracy": best})
    model.load_state_dict(
        torch.load(out / "best.pt", map_location=device, weights_only=True)
    )
    for dedup in ([False, True] if a.method == "clean" else [False]):
        summary, group, preds, groups = evaluate(model, val, device, dedup, a.dedup_iou)
        suffix = "_dedup" if dedup else ""
        write(
            out / ("metrics" + suffix + ".json"), {"variants": summary, "group": group}
        )
        save_csv(out / ("predictions" + suffix + ".csv"), preds)
        save_csv(out / ("groups" + suffix + ".csv"), groups)
    print("Saved", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--train", default="robust_data_v3/train.json")
    p.add_argument("--val", default="robust_data_v3/val_geometry.json")
    p.add_argument("--cache", default="robust_cache")
    p.add_argument("--output", default="robust_runs_v3")
    p.add_argument(
        "--method", choices=["clean", "augment", "consistency"], default="clean"
    )
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--consistency-weight", type=float, default=0.5)
    p.add_argument("--grid", type=int, default=48)
    p.add_argument("--sigma", type=float, default=0.025)
    p.add_argument("--dedup-iou", type=float, default=0.9)
    main(p.parse_args())
