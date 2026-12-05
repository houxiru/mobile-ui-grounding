"""Selected-checkpoint input sensitivities; no training or checkpoint reselection."""

import types

import numpy as np
import torch

from experiments.context.inputs import load
from experiments.context.models import ContinuationRanker
from experiments.context.settings import HERE, SOURCE, read, save_csv, write
from experiments.context.train import evaluate

MODES = [
    "unchanged",
    "zero_semantic",
    "zero_lexical_numeric",
    "zero_layout",
    "uniform_attention",
    "zero_learned_attention",
    "constant_half_gate",
    "branch_off",
]


def forward_probe(self, x):
    mode = self.probe_mode
    evidence = x["evidence"].clone()
    if mode == "zero_semantic":
        evidence[..., [0, 3, 5]] = 0
    if mode == "zero_lexical_numeric":
        evidence[..., [1, 2, 4, 6]] = 0
    if mode == "zero_layout":
        evidence[..., [5, 6, 7]] = 0
        evidence[..., 8:23] = 0  # retain OCR confidence (relative feature 15)
    mask = x["ocr_mask"]
    logits = (
        evidence[..., 0] / 0.07
        + 4 * evidence[..., 1]
        + 2 * evidence[..., 2]
        + evidence[..., 7]
    )
    if mode != "zero_learned_attention":
        logits = logits + self.attention(evidence).squeeze(-1)
    if mode == "uniform_attention":
        logits = torch.zeros_like(logits)
    weights = logits.masked_fill(~mask, -1e4).softmax(-1) * mask
    weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-12)
    mean = (weights[..., None] * evidence).sum(1)
    maximum = evidence.masked_fill(~mask[..., None], -1e4).max(1).values
    maximum = torch.where(
        mask.any(-1, keepdim=True), maximum, torch.zeros_like(maximum)
    )
    pooled = torch.cat([mean, maximum], -1)
    gate = torch.sigmoid(self.gate(pooled).squeeze(-1))
    if mode == "constant_half_gate":
        gate = torch.full_like(gate, 0.5)
    return 2 * torch.tanh(self.score(pooled).squeeze(-1)) * gate * mask.any(-1)


def main():
    torch.set_num_threads(2)
    examples = load("val", "frozen_aligned_text")
    records = []
    for seed in [42, 43, 44]:
        run = HERE / f"runs/frozen_aligned_text_seed{seed}"
        parent = torch.load(
            SOURCE / f"runs/n2000/crop_seed{seed}/best.pt", weights_only=True
        )
        model = ContinuationRanker("frozen_aligned_text", seed, parent).cuda()
        model.load_state_dict(torch.load(run / "best.pt", weights_only=True))
        expected, expected_preds = evaluate(model, examples)
        model.head.forward = types.MethodType(forward_probe, model.head)
        for mode in MODES:
            model.head.probe_mode = mode
            model.context_off = mode == "branch_off"
            metric, predictions = evaluate(model, examples)
            if mode == "unchanged":
                assert metric == expected and predictions == expected_preds
                assert metric["accuracy"] == read(run / "metrics.json")["accuracy"]
            records.append({"mode": mode, "seed": seed, **metric})
            save_csv(HERE / f"probes/{mode}_seed{seed}.csv", predictions)
    save_csv(HERE / "aligned_sensitivity_per_seed.csv", records)
    summaries = []
    for mode in MODES:
        rr = [r for r in records if r["mode"] == mode]
        summaries.append(
            {
                "mode": mode,
                "mean_accuracy": float(np.mean([r["accuracy"] for r in rr])),
                "seed_sd": float(np.std([r["accuracy"] for r in rr], ddof=1)),
            }
        )
    save_csv(HERE / "aligned_sensitivity_summary.csv", summaries)
    write(
        HERE / "aligned_sensitivity_audit.json",
        {
            "same_selected_checkpoints": True,
            "reselection": False,
            "new_training": False,
            "test_split_used": False,
            "interpretation": "exploratory input interventions may shift distributions; sensitivity is not causal attribution or a matched retraining ablation",
            "attention_limit": "the head also max-pools evidence; uniform attention does not remove all OCR evidence",
            "zero_layout_definition": "zero explicit relative geometry channels 0..14 and compatibility evidence 5..7; retain within-box semantic/lexical interactions 3..4, confidence, query flags, geometry-based retrieval and base candidate position",
        },
    )
    print(summaries)


if __name__ == "__main__":
    main()
