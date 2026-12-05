"""Read only original fixed candidate caches for the nested training-size comparison."""

import torch

from experiments.ranking.settings import HERE, read
from grounding.keys import candidates_key, image_key


def load(split, use_ocr, train_size=2000):
    root = HERE / "data"
    rows = read(root / (f"train_{train_size}.json" if split == "train" else "val.json"))
    memory = (
        torch.load(HERE / "original_ocr_memory.pt", weights_only=True)
        if use_ocr
        else None
    )
    lookup = {k: i for i, k in enumerate(memory["keys"])} if memory else None
    result = []
    for r in rows:
        x = torch.load(root / "cache" / (candidates_key(r) + ".pt"), weights_only=True)
        x["query"] = torch.load(
            root / "cache" / (r["id"] + "_q.pt"), weights_only=True
        ).reshape(1, -1)
        if memory:
            ii = [lookup[image_key(r["screen"], b)] for b in r["boxes"]]
            x["ocr_text"] = memory["screens"][r["screen"]]["features"][
                memory["indices"][ii]
            ]
            x["ocr_relative"] = memory["relative"][ii]
            x["ocr_mask"] = memory["mask"][ii]
        result.append((r, x))
    return result
