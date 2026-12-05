"""Two disjoint screenshot workers, identical EasyOCR settings and no proposal generation."""

import argparse
import time

import torch
from PIL import Image

from experiments.ranking.settings import HERE, PROTOCOL, ROOT, read, sha, write
from grounding.keys import valid_box


def main(worker, workers):
    torch.set_num_threads(2)
    import importlib.metadata

    import easyocr

    assert importlib.metadata.version("easyocr") == PROTOCOL["easyocr"]
    screens = sorted(
        {
            r["screen"]
            for split in ["train", "val"]
            for r in read(HERE / f"data/{split}.json")
        }
    )
    out = HERE / "ocr"
    out.mkdir(exist_ok=True)
    if worker == 0:
        write(out / "config.json", read(ROOT / "configs/ocr.json"))
    reader = None
    start = time.time()
    parsed = 0
    assigned = screens[worker::workers]
    for j, screen in enumerate(assigned):
        dest = out / f"{screen}.json"
        image = HERE / f"data/images/{screen}.jpg"
        h = sha(image)
        if dest.exists():
            assert read(dest)["image_sha256"] == h
            continue
        if reader is None:
            reader = easyocr.Reader(
                ["en"], gpu=True, download_enabled=False, verbose=False
            )
        with Image.open(image) as im:
            w, height = im.size
        words = []
        for polygon, text, confidence in reader.readtext(
            str(image), detail=1, paragraph=False
        ):
            confidence = float(confidence)
            text = str(text).strip()
            if confidence < 0.3 or not text:
                continue
            xs = [float(p[0]) / w for p in polygon]
            ys = [float(p[1]) / height for p in polygon]
            box = [
                max(0.0, min(xs)),
                max(0.0, min(ys)),
                min(1.0, max(xs)),
                min(1.0, max(ys)),
            ]
            if valid_box(box):
                words.append({"text": text, "box": box, "confidence": confidence})
        words.sort(key=lambda x: (x["box"][1], x["box"][0], x["text"]))
        write(dest, {"screen": screen, "image_sha256": h, "words": words})
        parsed += 1
        if parsed % 10 == 0:
            print(
                "OCR worker",
                worker,
                "assigned",
                j + 1,
                "/",
                len(assigned),
                "new",
                parsed,
                "elapsed",
                round(time.time() - start, 1),
                flush=True,
            )
    write(
        HERE / f"ocr_worker_{worker}_complete.json",
        {"assigned": len(assigned), "new": parsed},
    )
    print("OCR worker complete", worker, parsed, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--worker", type=int, required=True)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    main(a.worker, a.workers)
