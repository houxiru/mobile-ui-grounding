import torch

from experiments.context.settings import HERE, SOURCE, read
from grounding.keys import candidates_key, image_key


def load(split, method):
    rows = read(
        SOURCE / "data" / ("train_2000.json" if split == "train" else "val.json")
    )
    has_ocr = not method.endswith("capacity")
    aligned = "aligned" in method
    memory = (
        torch.load(SOURCE / "original_ocr_memory.pt", weights_only=True)
        if has_ocr
        else None
    )
    lookup = {k: i for i, k in enumerate(memory["keys"])} if memory else None
    evidence = (
        torch.load(HERE / "aligned_evidence.pt", weights_only=True) if aligned else None
    )
    result = []
    for r in rows:
        x = torch.load(
            SOURCE / "data/cache" / (candidates_key(r) + ".pt"), weights_only=True
        )
        x["query"] = torch.load(
            SOURCE / "data/cache" / (r["id"] + "_q.pt"), weights_only=True
        ).reshape(1, -1)
        if memory:
            ii = [lookup[image_key(r["screen"], b)] for b in r["boxes"]]
            x["ocr_mask"] = memory["mask"][ii]
            if aligned:
                x["evidence"] = evidence[r["id"]]
            else:
                x["ocr_text"] = memory["screens"][r["screen"]]["features"][
                    memory["indices"][ii]
                ]
                x["ocr_relative"] = memory["relative"][ii]
        result.append((r, x))
    return result
