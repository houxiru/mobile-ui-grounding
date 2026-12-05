"""Check OCR retrieval, ranker initialization and candidate-order invariance."""

import json

import numpy as np
import torch

from experiments.ranking.settings import HERE, PROTOCOL, write
from grounding.attention import ContextRanker, relative_features, retrieve
from grounding.model import geometry


def main():
    torch.set_num_threads(2)
    boxes = [[0.4, 0.4, 0.5, 0.5], [0.6, 0.7, 0.7, 0.8]]
    words = [
        {"text": "left", "box": [0.2, 0.4, 0.3, 0.5], "confidence": 0.9},
        {"text": "right", "box": [0.6, 0.4, 0.7, 0.5], "confidence": 0.8},
        {"text": "above", "box": [0.4, 0.2, 0.5, 0.3], "confidence": 0.95},
    ]
    rel = relative_features(
        boxes[0], [w["box"] for w in words], [w["confidence"] for w in words]
    )
    assert (
        rel.shape == (3, 16) and rel[0, 9] == 1 and rel[1, 10] == 1 and rel[2, 11] == 1
    )
    assert rel[0, 0] < 0 < rel[1, 0] and rel[2, 1] < 0
    original = [retrieve(b, words) for b in boxes]
    duplicated = [retrieve(b, words) for b in [boxes[1], boxes[0], boxes[0]]]
    for x, y in zip(original[0], duplicated[1]):
        assert np.array_equal(x, y)
    for x, y in zip(duplicated[1], duplicated[2]):
        assert np.array_equal(x, y)
    assert not retrieve(boxes[0], [])[2].any()
    torch.manual_seed(42)
    x = {
        "crop": torch.randn(2, 512),
        "query": torch.randn(1, 512),
        "context": torch.zeros(2, 512),
        "position": geometry(boxes),
        "similarity": torch.zeros(2, 1),
        "ocr_text": torch.randn(2, 12, 512),
        "ocr_relative": torch.randn(2, 12, 16),
        "ocr_mask": torch.tensor([[True] * 3 + [False] * 9, [False] * 12]),
    }
    states = []
    rngs = []
    outputs = {}
    models = {}
    for method in PROTOCOL["methods"]:
        torch.manual_seed(42)
        m = ContextRanker(method).eval()
        models[method] = m
        states.append(m.base.state_dict())
        rngs.append(torch.get_rng_state())
        outputs[method] = m(x)
    assert all(all(torch.equal(states[0][k], s[k]) for k in s) for s in states)
    assert all(torch.equal(rngs[0], s) for s in rngs)
    assert all(
        torch.equal(outputs["crop"], s) for s in outputs.values()
    ), "Zero-init did not preserve initial logits"
    m = models["ocr_layout_attention"]
    torch.nn.init.normal_(m.head.score[-1].weight, std=0.01)
    p = m(x)
    p.sum().backward()
    assert m.head.key.weight.grad.abs().sum() > 0
    assert m.head.relative.weight.grad.abs().sum() > 0
    assert torch.allclose(
        p[1], m.base(x)[1]
    ), "No-OCR candidate did not fall back to crop"
    order = torch.tensor([1, 0, 0])
    xx = {k: v if k == "query" else v[order] for k, v in x.items()}
    assert torch.allclose(
        m(xx), p[order], atol=1e-6
    ), "Permutation/duplication changed candidate scores"
    xx = {**x, "ocr_text": x["ocr_text"].clone()}
    xx["ocr_text"][:, 3:] = 1000
    assert torch.allclose(m(xx), p, atol=1e-6), "Padding tokens leaked into attention"
    mask = {**x, "ocr_mask": torch.zeros_like(x["ocr_mask"])}
    assert torch.isfinite(m(mask)).all() and torch.equal(m(mask), m.base(mask))
    counts = {
        method: sum(p.numel() for p in model.parameters())
        for method, model in models.items()
    }
    assert (
        abs(counts["crop_adapter"] - counts["ocr_layout_attention"])
        / counts["ocr_layout_attention"]
        < 0.01
    )
    report = {
        "implementation_tests_only": True,
        "passed": [
            "relative geometry directions",
            "retrieval proposal independence",
            "shared crop initialization and RNG",
            "zero residual initial equivalence",
            "attention and layout gradients",
            "empty OCR fallback",
            "padding mask",
            "permutation and exact duplication equivariance",
        ],
        "parameters": counts,
        "fixed_candidate_protocol": True,
    }
    write(HERE / "implementation_checks.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
