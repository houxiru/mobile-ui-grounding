"""Compact OCR text memory for original fixed candidates, with frozen text embeddings."""

import torch
from torch.nn import functional as F

from experiments.ranking.settings import HERE, PROTOCOL, read, sha, write
from grounding.attention import retrieve
from grounding.keys import image_key


def main():
    torch.set_num_threads(2)
    assert all((HERE / f"ocr_worker_{i}_complete.json").exists() for i in range(2))
    rows = read(HERE / "data/train.json") + read(HERE / "data/val.json")
    screens = sorted({r["screen"] for r in rows})
    raw = {s: read(HERE / f"ocr/{s}.json") for s in screens}
    texts = sorted({w["text"] for r in raw.values() for w in r["words"]})
    features = {}
    from transformers import CLIPModel, CLIPProcessor

    model = (
        CLIPModel.from_pretrained(PROTOCOL["clip"], revision=PROTOCOL["clip_revision"])
        .cuda()
        .eval()
    )
    processor = CLIPProcessor.from_pretrained(
        PROTOCOL["clip"], revision=PROTOCOL["clip_revision"]
    )
    for i in range(0, len(texts), 128):
        part = texts[i : i + 128]
        with torch.inference_mode():
            inp = processor(
                text=part,
                padding=True,
                truncation=True,
                max_length=77,
                return_tensors="pt",
            ).to("cuda")
            z = F.normalize(model.get_text_features(**inp), dim=-1).float().cpu()
        for text, v in zip(part, z):
            features[text] = v.clone()
        if i % 1280 == 0:
            print(
                "Encoded OCR strings",
                min(i + 128, len(texts)),
                "/",
                len(texts),
                flush=True,
            )
    memory = {}
    for screen in screens:
        words = raw[screen]["words"]
        memory[screen] = {
            "words": words,
            "features": (
                torch.stack([features[w["text"]] for w in words])
                if words
                else torch.zeros(1, 512)
            ),
        }
    unique = {}
    for r in rows:
        for b in r["boxes"]:
            unique[image_key(r["screen"], b)] = (r["screen"], b)
    keys = sorted(unique)
    indices = []
    relative = []
    masks = []
    for i, key in enumerate(keys):
        screen, box = unique[key]
        ids, rel, mask = retrieve(box, memory[screen]["words"], 12)
        indices.append(torch.from_numpy(ids))
        relative.append(torch.from_numpy(rel))
        masks.append(torch.from_numpy(mask))
        if (i + 1) % 5000 == 0:
            print("Original candidate OCR neighbors", i + 1, "/", len(keys), flush=True)
    dest = HERE / "original_ocr_memory.pt"
    torch.save(
        {
            "screens": memory,
            "keys": keys,
            "indices": torch.stack(indices),
            "relative": torch.stack(relative),
            "mask": torch.stack(masks),
        },
        dest,
    )
    write(
        HERE / "context_complete.json",
        {
            "screens": len(screens),
            "unique_texts": len(texts),
            "new_text_features": len(texts),
            "original_candidates": len(keys),
            "feature_sha256": sha(dest),
            "ocr_only_used_as_context": True,
            "empty_ocr_screens": sum(not memory[s]["words"] for s in screens),
        },
    )
    print("OCR context prepared", flush=True)


if __name__ == "__main__":
    main()
