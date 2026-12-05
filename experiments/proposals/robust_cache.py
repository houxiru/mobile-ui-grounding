"""Crop-only CLIP cache, shared across methods and proposal variants; no context branch."""

import argparse
import hashlib
from pathlib import Path

import torch
from PIL import Image
from torch.nn import functional as F
from tqdm import tqdm

from experiments.proposals.robust_data import digest, read, write

MODEL = "openai/clip-vit-base-patch32"


def image_key(screen, box):
    return digest([str(screen), box])


def query_key(text):
    return digest(["query", text])


def main(a):
    from transformers import CLIPModel, CLIPProcessor

    root = Path(a.root)
    out = Path(a.cache)
    out.mkdir(parents=True, exist_ok=True)
    cfg = {
        "version": 2,
        "model": MODEL,
        "view": "tight RGB crop stretched to 224 square; no center crop",
    }
    cfgpath = out / "config.json"
    if cfgpath.exists():
        assert (
            read(cfgpath)["preprocessing"] == cfg
        ), "Use a new cache directory for changed preprocessing."
    device = "cuda" if torch.cuda.is_available() else "cpu"
    revision_args = {"revision": a.revision} if getattr(a, "revision", None) else {}
    model = CLIPModel.from_pretrained(MODEL, **revision_args).to(device).eval()
    proc = CLIPProcessor.from_pretrained(MODEL, **revision_args)
    revision = getattr(model.config, "_commit_hash", None)
    if cfgpath.exists():
        assert (
            read(cfgpath)["model_revision"] == revision
        ), "Model version changed: use a new cache."
    write(cfgpath, {"preprocessing": cfg, "model_revision": revision})
    rows = [r for p in a.manifests for r in read(p)]
    screenshots = {}
    queries = {}
    for r in rows:
        queries[query_key(r["query"])] = r["query"]
        for v in r["variants"].values():
            for b in v["boxes"]:
                screenshots.setdefault(r["screen"], {})[image_key(r["screen"], b)] = b
    hashes = (
        read(out / "image_hashes.json") if (out / "image_hashes.json").exists() else {}
    )
    for screen, items in tqdm(screenshots.items(), desc="Screens"):
        path = root / "images" / (screen + ".jpg")
        h = hashlib.sha256(path.read_bytes()).hexdigest()
        if screen in hashes:
            assert hashes[screen] == h, "Screenshot changed: use a fresh cache."
        hashes[screen] = h
        missing = [(k, b) for k, b in items.items() if not (out / (k + ".pt")).exists()]
        if not missing:
            continue
        with Image.open(path) as src:
            im = src.convert("RGB")
            w, h = im.size
            for j in range(0, len(missing), a.batch):
                part = missing[j : j + a.batch]
                ims = []
                for _, b in part:
                    x1, y1 = int(b[0] * w), int(b[1] * h)
                    x2, y2 = min(w, max(x1 + 1, int(b[2] * w))), min(
                        h, max(y1 + 1, int(b[3] * h))
                    )
                    ims.append(im.crop((x1, y1, x2, y2)).resize((224, 224)))
                with torch.inference_mode():
                    inputs = proc(
                        images=ims, do_center_crop=False, return_tensors="pt"
                    ).to(device)
                    z = (
                        F.normalize(model.get_image_features(**inputs), dim=-1)
                        .float()
                        .cpu()
                    )
                for (k, _), v in zip(part, z):
                    tmp = out / (k + ".tmp")
                    torch.save(v, tmp)
                    tmp.replace(out / (k + ".pt"))
        write(out / "image_hashes.json", hashes)
    write(out / "image_hashes.json", hashes)
    uncached_queries = [
        (k, q) for k, q in queries.items() if not (out / (k + ".pt")).exists()
    ]
    for j in tqdm(range(0, len(uncached_queries), a.batch), desc="Queries"):
        part = uncached_queries[j : j + a.batch]
        with torch.inference_mode():
            inputs = proc(
                text=[q for _, q in part],
                padding=True,
                truncation=True,
                max_length=77,
                return_tensors="pt",
            ).to(device)
            z = F.normalize(model.get_text_features(**inputs), dim=-1).float().cpu()
        for (k, _), v in zip(part, z):
            tmp = out / (k + ".tmp")
            torch.save(v, tmp)
            tmp.replace(out / (k + ".pt"))
    print("Cache complete:", out, "device:", device)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="data")
    p.add_argument("--cache", default="robust_cache")
    p.add_argument(
        "--manifests",
        nargs="+",
        default=["robust_data/train.json", "robust_data/val.json"],
    )
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--revision", help="Pin CLIP to the frozen checkpoint revision")
    main(p.parse_args())
