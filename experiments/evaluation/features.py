"""Build original-candidate inputs using the pinned CLIP and training-only IDF."""

from collections import defaultdict

import torch
from PIL import Image
from torch.nn.functional import normalize
from transformers import CLIPModel, CLIPProcessor

from experiments.context.features import build_evidence
from experiments.evaluation.settings import (
    EXPLORATION,
    OUT,
    SOURCE,
    TEST,
    read,
    sha,
    write,
)
from grounding.attention import retrieve
from grounding.keys import image_key
from grounding.model import geometry, similarity


class Encoder:
    def __init__(self):
        cfg = read(SOURCE / "protocol.json")
        options = dict(revision=cfg["clip_revision"], local_files_only=True)
        self.model = CLIPModel.from_pretrained(cfg["clip"], **options).cuda().eval()
        self.processor = CLIPProcessor.from_pretrained(cfg["clip"], **options)
        self.lex = read(EXPLORATION / "lexical_statistics.json")

    def text(self, strings):
        values = {}
        for start in range(0, len(strings), 32):
            chunk = strings[start : start + 32]
            inputs = self.processor(
                text=chunk,
                padding=True,
                truncation=True,
                max_length=77,
                return_tensors="pt",
            ).to("cuda")
            feats = (
                normalize(self.model.get_text_features(**inputs), dim=-1).float().cpu()
            )
            values.update(zip(chunk, feats))
        return values

    @torch.inference_mode()
    def encode_screen(self, rows, image, ocr):
        screen = rows[0]["screen"]
        assert (
            all(r["screen"] == screen for r in rows)
            and ocr["screen"] == screen
            and sha(image) == ocr["image_sha256"]
        )
        words = ocr["words"]
        text = self.text(
            sorted({w["text"] for w in words} | {r["query"] for r in rows})
        )
        boxes = list({tuple(b): b for r in rows for b in r["boxes"]}.values())
        crops = []
        with Image.open(image) as src:
            im = src.convert("RGB")
            w, h = im.size
            for offset in range(0, len(boxes), 32):
                imgs = []
                for b in boxes[offset : offset + 32]:
                    x1, y1 = int(b[0] * w), int(b[1] * h)
                    x2, y2 = min(w, max(x1 + 1, int(b[2] * w))), min(
                        h, max(y1 + 1, int(b[3] * h))
                    )
                    imgs.append(im.crop((x1, y1, x2, y2)).resize((224, 224)))
                inp = self.processor(
                    images=imgs, do_center_crop=False, return_tensors="pt"
                ).to("cuda")
                crops.append(
                    normalize(self.model.get_image_features(**inp), dim=-1)
                    .float()
                    .cpu()
                )
        crops = torch.cat(crops)
        lookup = {image_key(screen, b): i for i, b in enumerate(boxes)}
        slots, rel, masks = zip(*(retrieve(b, words, 12) for b in boxes))
        memory = dict(
            screens={
                screen: dict(
                    words=words,
                    features=(
                        torch.stack([text[w["text"]] for w in words])
                        if words
                        else torch.zeros(1, 512)
                    ),
                )
            }
        )
        for key, vals in [("indices", slots), ("relative", rel), ("mask", masks)]:
            memory[key] = torch.stack([torch.from_numpy(v) for v in vals])
        data = {}
        for r in rows:
            idx = [lookup[image_key(screen, b)] for b in r["boxes"]]
            c = crops[idx]
            q = text[r["query"]].view(1, -1)
            data[r["id"]] = dict(
                crop=c,
                context=torch.zeros_like(c),
                query=q,
                position=geometry(r["boxes"]),
                similarity=similarity(c, r["boxes"]),
                ocr_mask=memory["mask"][idx],
                evidence=build_evidence(
                    r, q, memory, lookup, self.lex["idf"], self.lex["unseen_idf"]
                ),
            )
        return data


def main():
    torch.set_num_threads(2)
    encoder = Encoder()
    # Check the new preprocessing entry point against previously scored development inputs.
    from experiments.context.inputs import load

    sample = load("val", "frozen_aligned_text")[:8]
    max_error = defaultdict(float)
    for row, expected in sample:
        s = row["screen"]
        actual = encoder.encode_screen(
            [row], SOURCE / f"data/images/{s}.jpg", read(SOURCE / f"ocr/{s}.json")
        )[row["id"]]
        for k, value in actual.items():
            if value.dtype == torch.bool:
                assert torch.equal(value, expected[k])
            else:
                error = (value - expected[k]).abs().max().item()
                max_error[k] = max(max_error[k], error)
                assert error < 1e-4, (k, error)
    write(
        OUT / "dev_preprocessing_check.json",
        dict(queries=len(sample), max_absolute_errors=max_error),
    )
    screens = defaultdict(list)
    for row in read(TEST):
        screens[row["screen"]].append(
            {k: row[k] for k in ("id", "screen", "boxes", "query")}
        )
    folder = OUT / "features"
    folder.mkdir(exist_ok=True)
    pending = set(screens)
    hashes = {}
    while pending:
        ready = sorted(s for s in pending if (OUT / f"ocr/{s}.json").exists())
        if not ready:
            raise FileNotFoundError(f"Missing OCR for {len(pending)} screens")
        for s in ready:
            p = folder / f"{s}.pt"
            if not p.exists():
                data = encoder.encode_screen(
                    screens[s], OUT / f"images/{s}.jpg", read(OUT / f"ocr/{s}.json")
                )
                torch.save(data, p.with_suffix(".tmp"))
                p.with_suffix(".tmp").replace(p)
            hashes[s] = sha(p)
            pending.remove(s)
            if len(pending) % 100 == 0:
                print("Feature screens remaining", len(pending), flush=True)
    write(
        OUT / "feature_manifest.json",
        dict(
            screens=hashes,
            queries=sum(map(len, screens.values())),
            manifest_sha256=sha(TEST),
        ),
    )


if __name__ == "__main__":
    main()
