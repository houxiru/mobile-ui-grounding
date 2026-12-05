"""Real proposals from OmniParser v2 YOLO icon weights + optional EasyOCR boxes.
This is NOT the full OmniParser pipeline (no captions or official merge logic).
No target annotations are used to generate, filter, or rescue proposals.
"""

import argparse
from pathlib import Path

import torch
from PIL import Image

from experiments.proposals.robust_data import digest, positive, read, valid_box, write


def main(a):
    from huggingface_hub import HfApi, hf_hub_download
    from ultralytics import YOLO

    repository = "microsoft/OmniParser-v2.0"
    revision = HfApi().model_info(repository).sha
    weights = hf_hub_download(repository, "icon_detect/model.pt", revision=revision)
    detector = YOLO(weights)
    reader = None
    if a.ocr:
        import easyocr

        reader = easyocr.Reader(["en"], gpu=torch.cuda.is_available())
    rows = read(a.manifest)
    if a.limit:
        rows = sorted(rows, key=lambda r: digest(["detector-pilot", r["id"]]))[
            : a.limit
        ]
    configurations = {
        "det_low": (0.03, 0.5),
        "det_medium": (0.10, 0.5),
        "det_high": (0.25, 0.7),
    }
    out = Path(a.output)
    raw = out.parent / "detector_raw"
    raw.mkdir(parents=True, exist_ok=True)
    meta = {
        "model": repository,
        "revision": revision,
        "weights": "icon_detect/model.pt",
        "ocr": a.ocr,
        "configurations": configurations,
        "imgsz": a.imgsz,
        "max_det": 200,
        "implementation": "YOLO icon detector + EasyOCR concatenation; not full OmniParser",
    }
    fingerprint = digest(meta)
    collected = {}
    screens = sorted({r["screen"] for r in rows})
    for j, screen in enumerate(screens):
        cp = raw / (screen + "_" + fingerprint[:16] + ".json")
        path = Path(a.root) / "images" / (screen + ".jpg")
        if cp.exists():
            collected[screen] = read(cp)
            continue
        with Image.open(path) as im:
            w, h = im.size
        text_boxes = []
        if reader:
            for polygon, text, confidence in reader.readtext(str(path)):
                if confidence < 0.3:
                    continue
                xs = [p[0] / w for p in polygon]
                ys = [p[1] / h for p in polygon]
                # EasyOCR coordinates can be NumPy scalars. Keep manifests native
                # Python floats so derived evaluation labels are JSON booleans.
                b = [
                    float(x)
                    for x in [
                        max(0, min(xs)),
                        max(0, min(ys)),
                        min(1, max(xs)),
                        min(1, max(ys)),
                    ]
                ]
                if valid_box(b):
                    text_boxes.append(b)
        sets = {}
        for name, (conf, nms) in configurations.items():
            result = detector.predict(
                str(path),
                conf=conf,
                iou=nms,
                imgsz=a.imgsz,
                max_det=200,
                device=0 if torch.cuda.is_available() else "cpu",
                verbose=False,
            )[0]
            boxes = (
                result.boxes.xyxyn.cpu().tolist() if result.boxes is not None else []
            )
            boxes = [[max(0.0, min(1.0, float(v))) for v in b] for b in boxes]
            sets[name] = [b for b in boxes if valid_box(b)] + text_boxes
        write(cp, sets)
        collected[screen] = sets
        print(f"Parsed {j+1}/{len(screens)} screens", flush=True)
    generated = []
    for r in rows:
        item = {k: r[k] for k in ["id", "screen", "app", "query", "target_box"]}
        item["variants"] = {
            name: {"boxes": boxes, "positive": positive(boxes, r["target_box"])}
            for name, boxes in collected[r["screen"]].items()
        }
        generated.append(item)
    write(out, generated)
    write(
        out.with_suffix(".metadata.json"),
        meta
        | {
            "queries": len(rows),
            "screens": len(screens),
            "source_manifest_sha256": digest(read(a.manifest)),
        },
    )
    print("Saved real detector proposals:", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="data")
    p.add_argument("--manifest", default="robust_data/val.json")
    p.add_argument("--output", default="robust_data/detector_val.json")
    p.add_argument("--limit", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=1280)
    p.add_argument("--ocr", action="store_true")
    main(p.parse_args())
