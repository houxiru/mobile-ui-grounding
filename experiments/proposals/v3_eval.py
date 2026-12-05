"""Frozen-checkpoint diagnostics, reporting covered and missing-target cases separately."""

import argparse
import hashlib
from pathlib import Path

import torch

from experiments.proposals.robust_data import digest, read, write
from experiments.proposals.robust_train import evaluate, load_examples, save_csv
from grounding.model import Ranker


def evaluate_run(manifest, cache, run, out, dedup=False):
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    run = Path(run)
    out = Path(out)
    if (out / "metrics.json").exists():
        raise FileExistsError("Evaluation exists; use a new destination.")
    out.mkdir(parents=True, exist_ok=True)
    if read(run / "config.json")["cache_config"] != read(Path(cache) / "config.json"):
        raise ValueError("Checkpoint/cache CLIP revision or preprocessing mismatch")
    rows = read(manifest)
    model = Ranker("crop").to(device)
    model.load_state_dict(
        torch.load(run / "best.pt", map_location=device, weights_only=True)
    )
    summaries, group, preds, groups = evaluate(
        model, load_examples(manifest, cache), device, dedup
    )
    covered_ids = {
        r["id"] for r in rows if all(any(v["positive"]) for v in r["variants"].values())
    }
    # Dedup can change coverage; derive common coverage from evaluated predictions.
    covered_ids = {g["id"] for g in groups if g["all_covered"]}
    strata = []
    for name in dict.fromkeys(p["variant"] for p in preds):
        ps = [p for p in preds if p["variant"] == name]
        for label, part in [
            ("all", ps),
            ("covered", [p for p in ps if p["covered"]]),
            ("missing_target", [p for p in ps if not p["covered"]]),
            ("covered_in_every_condition", [p for p in ps if p["id"] in covered_ids]),
        ]:
            strata.append(
                {
                    "variant": name,
                    "stratum": label,
                    "n": len(part),
                    "click_accuracy": (
                        sum(p["correct"] for p in part) / len(part) if part else None
                    ),
                    "mean_confidence": (
                        sum(p["confidence"] for p in part) / len(part) if part else None
                    ),
                }
            )
    write(out / "metrics.json", {"variants": summaries, "group": group})
    save_csv(out / "predictions.csv", preds)
    save_csv(out / "groups.csv", groups)
    save_csv(out / "coverage_strata.csv", strata)
    write(
        out / "evaluation.json",
        {
            "manifest_sha256": digest(rows),
            "checkpoint_sha256": hashlib.sha256(
                (run / "best.pt").read_bytes()
            ).hexdigest(),
            "run": str(run),
            "dedup": dedup,
            "checkpoint_reselected": False,
            "source_run_config": read(run / "config.json"),
        },
    )
    print("Evaluation saved:", out)
    print(summaries)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True)
    p.add_argument("--cache", default="robust_cache_v2")
    p.add_argument("--run", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--dedup", action="store_true")
    a = p.parse_args()
    evaluate_run(a.manifest, a.cache, a.run, a.out, a.dedup)
