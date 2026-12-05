"""Original single-view/single-target training; only context inputs differ across methods."""

import argparse
import hashlib
import random
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.ranking.inputs import load
from experiments.ranking.settings import HERE, PROTOCOL, init_protocol, read, sha, write
from grounding.attention import ContextRanker
from grounding.io import save_csv


def to_device(x):
    return {k: v.cuda() for k, v in x.items()}


def state_hash(state):
    h = hashlib.sha256()
    for k, v in sorted(state.items()):
        h.update(k.encode())
        h.update(v.cpu().numpy().tobytes())
    return h.hexdigest()


@torch.no_grad()
def evaluate(model, examples):
    model.eval()
    loss = 0.0
    preds = []
    for r, x in examples:
        s = model(to_device(x))
        y = r["target"]
        order = s.argsort(descending=True)
        pred = int(order[0])
        rank = int((order == y).nonzero()[0, 0]) + 1
        loss += float(F.cross_entropy(s[None], torch.tensor([y], device="cuda")))
        b = r["boxes"][pred]
        target = r["boxes"][y]
        cx = (b[0] + b[2]) / 2
        cy = (b[1] + b[3]) / 2
        click = int(target[0] <= cx <= target[2] and target[1] <= cy <= target[3])
        preds.append(
            {
                "id": r["id"],
                "screen": r["screen"],
                "app": r["app"],
                "query": r["query"],
                "target": y,
                "prediction": pred,
                "rank": rank,
                "n_candidates": len(s),
                "correct": int(pred == y),
                "click_correct": click,
                "confidence": float(s.softmax(0)[pred]),
            }
        )
    n = len(preds)
    old_ids = {r["id"] for r in read(HERE / "data/val_old50.json")}
    old = [p for p in preds if p["id"] in old_ids]
    new = [p for p in preds if p["id"] not in old_ids]
    return {
        "n": n,
        "old50_accuracy": sum(p["correct"] for p in old) / len(old),
        "new250_accuracy": sum(p["correct"] for p in new) / len(new),
        "accuracy": sum(p["correct"] for p in preds) / n,
        "click_accuracy": sum(p["click_correct"] for p in preds) / n,
        "mrr": sum(1 / p["rank"] for p in preds) / n,
        "loss": loss / n,
    }, preds


def main(method, seed, train_size):
    init_protocol()
    torch.set_num_threads(2)
    assert torch.cuda.is_available()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    out = HERE / f"runs/n{train_size}/{method}_seed{seed}"
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    train = load("train", method.startswith("ocr_"), train_size)
    val = load("val", method.startswith("ocr_"))
    model = ContextRanker(method, head_seed=seed + 101).cuda()
    write(
        out / "config.json",
        {
            "method": method,
            "seed": seed,
            "train_size": train_size,
            "protocol": PROTOCOL,
            "initial_crop_hash": state_hash(model.base.state_dict()),
            "parameters": sum(p.numel() for p in model.parameters()),
            "train_sha256": sha(HERE / f"data/train_{train_size}.json"),
            "val_sha256": sha(HERE / "data/val.json"),
            "ocr_memory_sha256": sha(HERE / "original_ocr_memory.pt"),
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
        },
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=PROTOCOL["learning_rate"], weight_decay=0.01
    )
    order = list(range(len(train)))
    history = []
    best = -1.0
    start = time.time()
    for epoch in range(1, PROTOCOL["epochs"] + 1):
        model.train()
        random.shuffle(order)
        total = 0
        for off in range(0, len(order), PROTOCOL["batch"]):
            batch = order[off : off + PROTOCOL["batch"]]
            optimizer.zero_grad()
            loss = 0
            for i in batch:
                r, x = train[i]
                scores = model(to_device(x))
                y = torch.tensor([r["target"]], device="cuda")
                loss = loss + F.cross_entropy(scores[None], y) / len(batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += float(loss.detach()) * len(batch)
        metrics, _ = evaluate(model, val)
        row = {
            "epoch": epoch,
            "train_loss": total / len(train),
            "train_queries": len(train),
            "forwards_per_query": 1,
            "val_accuracy": metrics["accuracy"],
            "val_old50_accuracy": metrics["old50_accuracy"],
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
    model.load_state_dict(
        torch.load(out / "best.pt", map_location="cuda", weights_only=True)
    )
    metrics, predictions = evaluate(model, val)
    metrics.update(
        best_epoch=read(out / "best_epoch.json")["epoch"],
        parameters=sum(p.numel() for p in model.parameters()),
    )
    write(out / "metrics.json", metrics)
    save_csv(out / "predictions.csv", predictions)
    if method.startswith("ocr_"):
        model.context_off = True
        off, preds = evaluate(model, val)
        write(out / "context_off_metrics.json", off)
        save_csv(out / "context_off_predictions.csv", preds)
    write(
        out / "complete.json",
        {"complete": True, "checkpoint_sha256": sha(out / "best.pt")},
    )
    print("Completed", method, seed, metrics, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--method", choices=PROTOCOL["methods"], required=True)
    p.add_argument("--seed", type=int, choices=PROTOCOL["seeds"], required=True)
    p.add_argument(
        "--train-size", type=int, choices=PROTOCOL["train_sizes"], required=True
    )
    a = p.parse_args()
    main(a.method, a.seed, a.train_size)
