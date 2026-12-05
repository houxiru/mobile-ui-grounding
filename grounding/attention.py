"""Fixed original candidates: mean OCR context, text attention, relative-layout attention."""

import math

import numpy as np
import torch
from torch import nn

from experiments.ranking.settings import PROTOCOL
from grounding.model import Ranker


def relative_features(box, ocr_boxes, confidences):
    b = np.asarray(box, dtype=np.float64)
    t = np.asarray(ocr_boxes, dtype=np.float64).reshape(-1, 4)
    if not len(t):
        return np.empty((0, 16), dtype=np.float32)
    center = (b[:2] + b[2:]) / 2
    tc = (t[:, :2] + t[:, 2:]) / 2
    wh = np.maximum(b[2:] - b[:2], 1e-6)
    tw = np.maximum(t[:, 2:] - t[:, :2], 1e-6)
    delta = tc - center
    inter = np.maximum(0, np.minimum(b[2:], t[:, 2:]) - np.maximum(b[:2], t[:, :2]))
    overlap = inter / np.minimum(wh, tw)
    area = inter.prod(1)
    iou = area / (wh.prod() + tw.prod(1) - area + 1e-12)
    directions = np.stack(
        [
            tc[:, 0] < center[0],
            tc[:, 0] > center[0],
            tc[:, 1] < center[1],
            tc[:, 1] > center[1],
        ],
        1,
    )
    inside = ((tc >= b[:2]) & (tc <= b[2:])).all(1)
    containing = ((center >= t[:, :2]) & (center <= t[:, 2:])).all(1)
    return np.column_stack(
        [
            delta,
            np.abs(delta),
            np.clip(np.log(tw / wh), -5, 5),
            overlap,
            iou,
            directions,
            inside,
            containing,
            np.asarray(confidences),
        ]
    ).astype(np.float32)


def retrieve(box, words, k=12):
    """Uses one candidate and fixed screenshot OCR only; no query, labels or other candidates."""
    ids = np.zeros(k, dtype=np.int64)
    rel = np.zeros((k, 16), dtype=np.float32)
    mask = np.zeros(k, dtype=bool)
    if not words:
        return ids, rel, mask
    boxes = np.asarray([w["box"] for w in words], dtype=np.float64)
    all_rel = relative_features(box, boxes, [w["confidence"] for w in words])
    b = np.asarray(box)
    gap = np.maximum(0, np.maximum(boxes[:, :2] - b[2:], b[:2] - boxes[:, 2:]))
    distance = np.linalg.norm(gap, axis=1) + 0.1 * np.linalg.norm(
        all_rel[:, :2], axis=1
    )
    nearest = sorted(range(len(words)), key=lambda j: (float(distance[j]), j))
    selected = [j for j in nearest if all_rel[j, 8] > 0][:4]
    # Include aligned left/right/above/below references before filling nearest slots.
    for direction, alignment in [(9, 7), (10, 7), (11, 6), (12, 6)]:
        aligned = [
            j
            for j in nearest
            if all_rel[j, direction] > 0 and all_rel[j, alignment] > 0
        ]
        if aligned and aligned[0] not in selected:
            selected.append(aligned[0])
    for j in nearest:
        if j not in selected:
            selected.append(j)
        if len(selected) >= k:
            break
    selected = selected[:k]
    n = len(selected)
    ids[:n] = selected
    rel[:n] = all_rel[selected]
    mask[:n] = True
    return ids, rel, mask


class OCRHead(nn.Module):
    def __init__(self, d=64):
        super().__init__()
        self.d = d
        self.query = nn.Linear(1032, d)
        self.key = nn.Linear(512, d)
        self.value = nn.Linear(512, d)
        self.relative = nn.Linear(16, d)
        self.score = nn.Sequential(
            nn.Linear(2 * d + 8, 128), nn.GELU(), nn.Linear(128, 1)
        )
        nn.init.zeros_(self.score[-1].weight)
        nn.init.zeros_(self.score[-1].bias)

    def forward(self, x, use_layout, mean_context=False):
        c = x["crop"]
        q = x["query"].expand_as(c)
        pos = x["position"]
        query = torch.tanh(
            self.query(torch.cat([q * math.sqrt(512), c * math.sqrt(512), pos], 1))
        )
        tokens = x["ocr_text"] * math.sqrt(512)
        mask = x["ocr_mask"]
        geometry = (
            self.relative(x["ocr_relative"])
            if use_layout
            else torch.zeros((*mask.shape, self.d), device=c.device)
        )
        keys = self.key(tokens) + geometry
        values = self.value(tokens) + geometry
        logits = torch.einsum("nd,nkd->nk", query, keys) / math.sqrt(self.d)
        weights = (
            mask.float()
            if mean_context
            else logits.masked_fill(~mask, -1e4).softmax(-1) * mask
        )
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-12)
        context = (weights.unsqueeze(-1) * values).sum(1)
        delta = (
            self.score(torch.cat([query, context, pos], 1)).squeeze(-1)
            / PROTOCOL["residual_temperature"]
        )
        return delta * mask.any(-1)


class ContextRanker(nn.Module):
    def __init__(self, method="ocr_layout_attention", head_seed=143):
        super().__init__()
        self.method = method
        self.context_off = False
        self.base = Ranker("crop")
        # Head construction must not advance the shared crop/dropout RNG sequence.
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(head_seed)
            if method == "crop":
                self.head = None
            elif method == "crop_adapter":
                self.head = nn.Sequential(
                    nn.Linear(1032, 129),
                    nn.GELU(),
                    nn.Linear(129, 128),
                    nn.GELU(),
                    nn.Linear(128, 1),
                )
                nn.init.zeros_(self.head[-1].weight)
                nn.init.zeros_(self.head[-1].bias)
            elif method in ["ocr_mean", "ocr_attention", "ocr_layout_attention"]:
                self.head = OCRHead(PROTOCOL["attention_dim"])
            else:
                raise ValueError(method)

    def forward(self, x):
        base = self.base(x)
        if self.head is None or self.context_off:
            return base
        if self.method == "crop_adapter":
            c = x["crop"]
            q = x["query"].expand_as(c)
            delta = (
                self.head(
                    torch.cat(
                        [q * math.sqrt(512), c * math.sqrt(512), x["position"]], 1
                    )
                ).squeeze(-1)
                / PROTOCOL["residual_temperature"]
            )
        else:
            delta = self.head(
                x, self.method == "ocr_layout_attention", self.method == "ocr_mean"
            )
        return base + delta
