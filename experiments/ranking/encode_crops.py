"""Compact frozen CLIP features for unchanged original candidates; original candidate ordering."""

import time

import torch
from PIL import Image
from torch.nn import functional as F

from experiments.ranking.settings import HERE, PROTOCOL, read, sha, write
from grounding.keys import candidates_key, image_key, query_key
from grounding.model import geometry, similarity


def main():
    torch.set_num_threads(2)
    assert read(HERE / "images_complete.json")["all_images_present"]
    from transformers import CLIPModel, CLIPProcessor

    model = (
        CLIPModel.from_pretrained(PROTOCOL["clip"], revision=PROTOCOL["clip_revision"])
        .cuda()
        .eval()
    )
    processor = CLIPProcessor.from_pretrained(
        PROTOCOL["clip"], revision=PROTOCOL["clip_revision"]
    )
    rows = read(HERE / "data/train.json") + read(HERE / "data/val.json")
    screens = {}
    queries = {}
    for r in rows:
        queries[query_key(r["query"])] = r["query"]
        for b in r["boxes"]:
            screens.setdefault(r["screen"], {})[image_key(r["screen"], b)] = b
    features = {}
    hashes = {}
    start = time.time()
    for si, (screen, items) in enumerate(screens.items()):
        image = HERE / f"data/images/{screen}.jpg"
        hashes[screen] = sha(image)
        candidates = list(items.items())
        with Image.open(image) as src:
            im = src.convert("RGB")
            w, h = im.size
            for i in range(0, len(candidates), 32):
                part = candidates[i : i + 32]
                ims = []
                for key, b in part:
                    x1, y1 = int(b[0] * w), int(b[1] * h)
                    x2 = min(w, max(x1 + 1, int(b[2] * w)))
                    y2 = min(h, max(y1 + 1, int(b[3] * h)))
                    ims.append(im.crop((x1, y1, x2, y2)).resize((224, 224)))
                with torch.inference_mode():
                    inp = processor(
                        images=ims, do_center_crop=False, return_tensors="pt"
                    ).to("cuda")
                    z = (
                        F.normalize(model.get_image_features(**inp), dim=-1)
                        .float()
                        .cpu()
                    )
                for (key, _), value in zip(part, z):
                    features[key] = value.clone()
        if (si + 1) % 50 == 0:
            print(
                "CLIP screenshots",
                si + 1,
                "/",
                len(screens),
                "elapsed",
                round(time.time() - start, 1),
                flush=True,
            )
    query_items = list(queries.items())
    for i in range(0, len(query_items), 32):
        part = query_items[i : i + 32]
        with torch.inference_mode():
            inp = processor(
                text=[t for _, t in part],
                padding=True,
                truncation=True,
                max_length=77,
                return_tensors="pt",
            ).to("cuda")
            z = F.normalize(model.get_text_features(**inp), dim=-1).float().cpu()
        for (key, _), value in zip(part, z):
            features[key] = value.clone()
    torch.save(features, HERE / "crop_query_features.pt")
    cache = HERE / "data/cache"
    cache.mkdir(exist_ok=True)
    for r in rows:
        dest = cache / (candidates_key(r) + ".pt")
        if not dest.exists():
            c = torch.stack([features[image_key(r["screen"], b)] for b in r["boxes"]])
            torch.save(
                {
                    "crop": c,
                    "context": torch.zeros_like(c),
                    "position": geometry(r["boxes"]),
                    "similarity": similarity(c, r["boxes"]),
                },
                dest,
            )
        torch.save(
            features[query_key(r["query"])].reshape(1, -1).clone(),
            cache / (r["id"] + "_q.pt"),
        )
    write(HERE / "image_hashes.json", hashes)
    write(
        HERE / "clip_complete.json",
        {
            "screens": len(screens),
            "queries": len(rows),
            "unique_crop_vectors": sum(len(v) for v in screens.values()),
            "revision": model.config._commit_hash,
            "candidate_boxes_changed": False,
        },
    )
    print("Original crop/query cache complete", flush=True)


if __name__ == "__main__":
    main()
