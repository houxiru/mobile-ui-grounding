"""Query/OCR matching without labels or validation-fitted statistics."""

import math
import re
from collections import Counter

import torch

from experiments.context.settings import HERE, SOURCE, read, sha, write
from grounding.keys import image_key

STOP = set(
    "a an the this that these those click tap press select choose please on in at to of for and or with from is are it its button icon image picture symbol option item box field entry menu screen app".split()
)
ORDINAL = {
    s: i + 1
    for i, s in enumerate(
        [
            "first",
            "second",
            "third",
            "fourth",
            "fifth",
            "sixth",
            "seventh",
            "eighth",
            "ninth",
            "tenth",
        ]
    )
}


def tokens(text):
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def query_flags(query):
    q = query.lower()
    tests = [
        r"\b(left of|to the left|left side of)\b",
        r"\b(right of|to the right|right side of)\b",
        r"\b(above|over|on top of)\b",
        r"\b(below|under|beneath)\b",
        r"\b(next to|beside|besides|near|adjacent)\b",
    ]
    flags = [float(bool(re.search(t, q))) for t in tests]
    t = tokens(q)
    ordinal = next((v / 10 for k, v in ORDINAL.items() if k in t), 0.0)
    return torch.tensor(
        flags
        + [
            ordinal,
            float(any(s.isdigit() for s in t)),
            float(bool(t & {"icon", "image", "picture", "symbol"})),
        ]
    )


def relation_compatibility(relative, flags):
    # Relative deltas point FROM candidate TO OCR. Target left of text => OCR dx > 0.
    dx, dy = relative[..., 0], relative[..., 1]
    horizontal = relative[..., 7].clamp(0, 1)
    vertical = relative[..., 6].clamp(0, 1)
    directions = torch.stack(
        [
            (dx > 0) * horizontal,
            (dx < 0) * horizontal,
            (dy > 0) * vertical,
            (dy < 0) * vertical,
            torch.exp(-torch.sqrt(dx**2 + dy**2) / 0.1),
        ],
        -1,
    )
    return (directions * flags[:5]).sum(-1) / flags[:5].sum().clamp_min(1.0)


def build_evidence(row, query, memory, lookup, idf, default_idf):
    indices = [lookup[image_key(row["screen"], b)] for b in row["boxes"]]
    slots = memory["indices"][indices]
    rel = memory["relative"][indices]
    mask = memory["mask"][indices]
    screen = memory["screens"][row["screen"]]
    feats = screen["features"][slots]
    sem = torch.einsum("nkd,d->nk", feats.float(), query.reshape(-1).float())
    qt = tokens(row["query"]) - STOP
    nums = {s for s in qt if s.isdigit()}
    denominator = sum(idf.get(s, default_idf) for s in qt) or 1.0
    lex = torch.zeros_like(sem)
    numeric = torch.zeros_like(sem)
    for i in range(len(slots)):
        for j in range(slots.shape[1]):
            if mask[i, j]:
                wt = tokens(screen["words"][int(slots[i, j])]["text"])
                lex[i, j] = sum(idf.get(s, default_idf) for s in qt & wt) / denominator
                numeric[i, j] = float(bool(nums) and nums <= wt)
    flags = query_flags(row["query"])
    compatible = relation_compatibility(rel, flags)
    inside = rel[..., 13]
    first = torch.stack(
        [
            sem,
            lex,
            numeric,
            sem * inside,
            lex * inside,
            sem * compatible,
            lex * compatible,
            compatible,
        ],
        -1,
    )
    result = torch.cat([first, rel, flags.expand(*sem.shape, 8)], -1)
    return result * mask[..., None]


def main():
    torch.set_num_threads(2)
    out = HERE / "aligned_evidence.pt"
    if out.exists():
        raise FileExistsError(out)
    train = read(SOURCE / "data/train_2000.json")
    val = read(SOURCE / "data/val.json")
    memory = torch.load(SOURCE / "original_ocr_memory.pt", weights_only=True)
    screens = sorted({r["screen"] for r in train})
    counts = Counter()
    for screen in screens:
        counts.update(
            set().union(
                *(tokens(w["text"]) for w in memory["screens"][screen]["words"])
            )
        )
    idf = {t: math.log((1 + len(screens)) / (1 + n)) + 1 for t, n in counts.items()}
    default_idf = math.log(1 + len(screens)) + 1
    lookup = {k: i for i, k in enumerate(memory["keys"])}
    evidence = {}
    for row in train + val:
        query = torch.load(
            SOURCE / "data/cache" / (row["id"] + "_q.pt"), weights_only=True
        )
        evidence[row["id"]] = build_evidence(
            row, query, memory, lookup, idf, default_idf
        )
    torch.save(evidence, out)
    write(
        HERE / "lexical_statistics.json",
        {
            "training_screens": screens,
            "idf": idf,
            "unseen_idf": default_idf,
            "fitted_on": "training OCR screen text only",
        },
    )
    write(
        HERE / "evidence_audit.json",
        {
            "queries": len(evidence),
            "features": 32,
            "train_manifest_sha256": sha(SOURCE / "data/train_2000.json"),
            "val_manifest_sha256": sha(SOURCE / "data/val.json"),
            "ocr_memory_sha256": sha(SOURCE / "original_ocr_memory.pt"),
            "evidence_sha256": sha(out),
            "label_used_in_features": False,
            "test_split_used": False,
        },
    )
    print("Prepared label-free aligned evidence", len(evidence), flush=True)


if __name__ == "__main__":
    main()
