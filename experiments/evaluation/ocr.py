"""Run the same fixed EasyOCR English reader as development on reserved screens."""

import argparse
from importlib.metadata import version

import easyocr
import torch
from PIL import Image

from experiments.evaluation.settings import OUT, SOURCE, TEST, read, sha, write
from grounding.keys import valid_box


def main(worker):
    torch.set_num_threads(2)
    config = read(SOURCE / "protocol.json")
    assert version("easyocr") == config["easyocr"]
    reader = easyocr.Reader(
        config["ocr_languages"], gpu=True, download_enabled=False, verbose=False
    )
    screens = sorted({r["screen"] for r in read(TEST)})[worker::2]
    pending = set(screens)
    while pending:
        available = sorted(
            s for s in pending if (OUT / "images" / (s + ".jpg")).is_file()
        )
        if not available:
            raise FileNotFoundError(sorted(pending))
        for screen in available:
            image = OUT / "images" / (screen + ".jpg")
            dest = OUT / "ocr" / (screen + ".json")
            if dest.exists():
                assert read(dest)["image_sha256"] == sha(image)
            else:
                with Image.open(image) as im:
                    w, h = im.size
                words = []
                for polygon, text, confidence in reader.readtext(
                    str(image), detail=1, paragraph=False
                ):
                    if confidence < config["ocr_confidence_min"] or not text.strip():
                        continue
                    xs, ys = zip(*polygon)
                    box = [
                        max(0.0, float(min(xs)) / w),
                        max(0.0, float(min(ys)) / h),
                        min(1.0, float(max(xs)) / w),
                        min(1.0, float(max(ys)) / h),
                    ]
                    if valid_box(box):
                        words.append(
                            dict(
                                text=text.strip(), confidence=float(confidence), box=box
                            )
                        )
                words.sort(key=lambda x: (x["box"][1], x["box"][0], x["text"]))
                write(dest, dict(screen=screen, image_sha256=sha(image), words=words))
            pending.remove(screen)
            if len(pending) % 50 == 0:
                print("Worker", worker, "remaining screens", len(pending), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("worker", type=int, choices=[0, 1])
    main(p.parse_args().worker)
