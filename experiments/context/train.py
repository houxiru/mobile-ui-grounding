"""Matched continuation from a fixed, previously selected crop checkpoint."""

import argparse
import hashlib
import random
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.context.inputs import load
from experiments.context.models import ContinuationRanker
from experiments.context.settings import (
    HERE,
    PROTOCOL,
    SOURCE,
    read,
    save_csv,
    sha,
    write,
)


def state_hash(state):
    h = hashlib.sha256()
    for k, v in sorted(state.items()):
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def to_device(x):
    return {k: v.cuda() for k, v in x.items()}


@torch.no_grad()
def evaluate(model, examples):
    model.eval()
    preds, losses = [], []
    for r, x in examples:
        scores = model(to_device(x))
        y = r["target"]
        order = scores.argsort(descending=True)
        pred = int(order[0])
        rank = int((order == y).nonzero()[0, 0]) + 1
        losses.append(
            float(F.cross_entropy(scores[None], torch.tensor([y], device="cuda")))
        )
        b, t = r["boxes"][pred], r["boxes"][y]
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        preds.append(
            {
                "id": r["id"],
                "screen": r["screen"],
                "app": r["app"],
                "query": r["query"],
                "target": y,
                "prediction": pred,
                "rank": rank,
                "n_candidates": len(scores),
                "correct": int(pred == y),
                "click_correct": int(t[0] <= cx <= t[2] and t[1] <= cy <= t[3]),
                "confidence": float(scores.softmax(0)[pred]),
            }
        )
    return {
        "n": len(preds),
        "accuracy": float(np.mean([r["correct"] for r in preds])),
        "click_accuracy": float(np.mean([r["click_correct"] for r in preds])),
        "mrr": float(np.mean([1 / r["rank"] for r in preds])),
        "loss": float(np.mean(losses)),
    }, preds


def main(method, seed, *, output=HERE, load_examples=load, protocol=PROTOCOL):
    from grounding.io import ensure_protocol

    ensure_protocol(output, protocol)
    torch.set_num_threads(2)
    assert torch.cuda.is_available()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    out = output / f"runs/{method}_seed{seed}"
    out.mkdir(parents=True, exist_ok=False)
    parent = SOURCE / f"runs/n2000/crop_seed{seed}/best.pt"
    parent_state = torch.load(parent, map_location="cpu", weights_only=True)
    model = ContinuationRanker(method, seed, parent_state).cuda()
    initial_hash = state_hash(model.base.state_dict())
    config = {
        "method": method,
        "seed": seed,
        "protocol": protocol,
        "parent_checkpoint": str(parent),
        "parent_sha256": sha(parent),
        "parent_epoch": read(parent.parent / "best_epoch.json")["epoch"],
        "initial_base_hash": initial_hash,
        "initial_head_hash": state_hash(model.head.state_dict()),
        "parameters": sum(p.numel() for p in model.parameters()),
        "trainable_parameters": sum(
            p.numel() for p in model.parameters() if p.requires_grad
        ),
        "train_sha256": sha(SOURCE / "data/train_2000.json"),
        "val_sha256": sha(SOURCE / "data/val.json"),
    }
    write(out / "config.json", config)
    train, val = load_examples("train", method), load_examples("val", method)
    zero, preds = evaluate(model, val)
    expected = read(parent.parent / "metrics.json")
    assert abs(zero["accuracy"] - expected["accuracy"]) < 1e-12, (zero, expected)
    write(out / "epoch_zero_metrics.json", zero)
    save_csv(out / "epoch_zero_predictions.csv", preds)
    head_lr = (
        protocol["aligned_head_learning_rate"]
        if "aligned" in method
        else protocol["standard_head_learning_rate"]
    )
    groups = [{"params": model.head.parameters(), "lr": head_lr}]
    if not model.frozen_base:
        groups.append(
            {"params": model.base.parameters(), "lr": protocol["base_learning_rate"]}
        )
    optimizer = torch.optim.AdamW(groups, weight_decay=protocol["weight_decay"])
    order = list(range(len(train)))
    best, history = -1.0, []
    start = time.time()
    for epoch in range(1, protocol["epochs"] + 1):
        model.train()
        assert model.base.training != model.frozen_base
        random.shuffle(order)
        total = 0.0
        for off in range(0, len(order), protocol["batch"]):
            batch = order[off : off + protocol["batch"]]
            optimizer.zero_grad()
            loss = 0
            for i in batch:
                r, x = train[i]
                scores = model(to_device(x))
                loss = loss + F.cross_entropy(
                    scores[None], torch.tensor([r["target"]], device="cuda")
                ) / len(batch)
            loss.backward()
            if model.frozen_base:
                assert all(p.grad is None for p in model.base.parameters())
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad],
                protocol["gradient_clip"],
            )
            optimizer.step()
            total += float(loss.detach()) * len(batch)
        metrics, preds = evaluate(model, val)
        row = {
            "epoch": epoch,
            "train_loss": total / len(train),
            "val_accuracy": metrics["accuracy"],
            "val_loss": metrics["loss"],
            "val_mrr": metrics["mrr"],
            "elapsed_seconds": time.time() - start,
        }
        history.append(row)
        save_csv(out / "history.csv", history)
        print(row, flush=True)
        if metrics["accuracy"] > best:
            best = metrics["accuracy"]
            torch.save(model.state_dict(), out / "best.pt")
            write(out / "best_epoch.json", {"epoch": epoch, "val_accuracy": best})
    torch.save(model.state_dict(), out / "last.pt")
    write(out / "fixed_epoch10_metrics.json", metrics)
    save_csv(out / "fixed_epoch10_predictions.csv", preds)
    final_hash = state_hash(model.base.state_dict())
    if model.frozen_base:
        assert final_hash == initial_hash
    model.load_state_dict(torch.load(out / "best.pt", weights_only=True))
    metrics, preds = evaluate(model, val)
    metrics.update(
        best_epoch=read(out / "best_epoch.json")["epoch"],
        parameters=config["parameters"],
        trainable_parameters=config["trainable_parameters"],
    )
    write(out / "metrics.json", metrics)
    save_csv(out / "predictions.csv", preds)
    model.context_off = True
    off, off_preds = evaluate(model, val)
    write(out / "context_off_metrics.json", off)
    save_csv(out / "context_off_predictions.csv", off_preds)
    write(
        out / "complete.json",
        {
            "complete": True,
            "checkpoint_sha256": sha(out / "best.pt"),
            "final_base_hash": final_hash,
            "base_unchanged": final_hash == initial_hash,
            "parent_unchanged": sha(parent) == config["parent_sha256"],
            "test_split_used": False,
        },
    )
    print("Complete", method, seed, metrics, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--method", choices=PROTOCOL["methods"], required=True)
    p.add_argument("--seed", type=int, choices=PROTOCOL["seeds"], required=True)
    a = p.parse_args()
    main(a.method, a.seed)
