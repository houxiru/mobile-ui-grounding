"""Check context heads against the parent crop checkpoint."""

import torch

from experiments.context.features import query_flags, relation_compatibility
from experiments.context.inputs import load
from experiments.context.models import ContinuationRanker
from experiments.context.settings import HERE, PROTOCOL, SOURCE, write
from experiments.context.train import state_hash, to_device


def main():
    torch.set_num_threads(2)
    rel = torch.zeros(1, 2, 16)
    rel[0, :, 0] = torch.tensor([0.1, -0.1])
    rel[..., 7] = 1
    assert relation_compatibility(
        rel, query_flags("icon to the left of settings")
    ).tolist() == [[1.0, 0.0]]
    assert relation_compatibility(
        rel, query_flags("icon to the right of settings")
    ).tolist() == [[0.0, 1.0]]
    rel[..., 1] = rel[..., 0]
    rel[..., 6] = 1
    assert relation_compatibility(rel, query_flags("icon above settings")).tolist() == [
        [1.0, 0.0]
    ]
    assert relation_compatibility(rel, query_flags("icon below settings")).tolist() == [
        [0.0, 1.0]
    ]
    parent = torch.load(SOURCE / "runs/n2000/crop_seed42/best.pt", weights_only=True)
    for method in PROTOCOL["methods"]:
        model = ContinuationRanker(method, 42, parent).cuda()
        _, example = load("val", method)[0]
        x = to_device(example)
        model.eval()
        assert torch.equal(model(x), model.base(x)), method
        if model.frozen_base:
            old_hash = state_hash(model.base.state_dict())
            model.train()
            assert not model.base.training
            assert torch.equal(model.base(x), model.base(x))
            loss = model(x).square().mean()
            loss.backward()
            assert all(p.grad is None for p in model.base.parameters())
            optimizer = torch.optim.AdamW(model.head.parameters(), lr=0.001)
            optimizer.step()
            assert state_hash(model.base.state_dict()) == old_hash
        if "aligned" in method:
            model.eval()
            empty = dict(x)
            empty["ocr_mask"] = torch.zeros_like(x["ocr_mask"])
            assert torch.equal(model(empty), model.base(empty))
            # Geometry control is invariant to all removed text-evidence channels.
            if method.endswith("geometry"):
                modified = dict(x)
                modified["evidence"] = x["evidence"].clone()
                modified["evidence"][..., :7] += 100
                assert torch.equal(model(x), model(modified))
        print("Implementation checks passed:", method, flush=True)
    write(
        HERE / "implementation_checks.json",
        {
            "passed": True,
            "research_result": False,
            "checks": [
                "relation direction signs",
                "zero-initial residual preserves parent",
                "frozen base has no gradient/update/dropout",
                "empty OCR produces zero residual",
                "geometry control excludes text channels",
            ],
        },
    )


if __name__ == "__main__":
    main()
