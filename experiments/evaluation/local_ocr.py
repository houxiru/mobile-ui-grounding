"""Run the original trainer with a candidate-center mask on both splits."""

from experiments.context import train as trainer
from experiments.context.inputs import load
from experiments.evaluation.settings import EXPLORATION, OUT, SEEDS, read, write


def local_examples(split, method):
    examples = load(split, method)
    original_slots = local_slots = candidates = with_local = 0
    for _, x in examples:
        # 8 matching features precede the 16 relative features. Feature 13
        # of relative_features is OCR-center containment, inclusive at edges.
        original = x["ocr_mask"]
        local = original & x["evidence"][..., 8 + 13].bool()
        x["ocr_mask"] = local
        x["evidence"] = x["evidence"] * local.unsqueeze(-1)
        original_slots += int(original.sum())
        local_slots += int(local.sum())
        candidates += len(local)
        with_local += int(local.any(1).sum())
    assert 0 < local_slots < original_slots
    write(
        OUT / "local" / f"{split}_mask_counts.json",
        dict(
            original_slots=original_slots,
            local_slots=local_slots,
            candidates=candidates,
            candidates_with_local=with_local,
        ),
    )
    return examples


if __name__ == "__main__":
    output = OUT / "local"
    method = "frozen_aligned_local_text"
    protocol = dict(
        trainer.PROTOCOL,
        version="candidate_local_v1",
        methods=[method],
        intervention="Keep retrieved OCR slots whose center falls inside each candidate.",
    )
    for seed in SEEDS:
        trainer.main(
            method, seed, output=output, load_examples=local_examples, protocol=protocol
        )
        folder = output / f"runs/{method}_seed{seed}"
        original = read(
            EXPLORATION / f"runs/frozen_aligned_text_seed{seed}/config.json"
        )
        current = read(folder / "config.json")
        for k in (
            "initial_head_hash",
            "initial_base_hash",
            "trainable_parameters",
            "parent_sha256",
        ):
            assert current[k] == original[k], k
