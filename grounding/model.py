import torch
from torch import nn
from torch.nn import functional as F


class Ranker(nn.Module):
    """Only these neural layers train; CLIP embeddings are cached/frozen."""

    def __init__(self, variant="crop", dim=512):
        super().__init__()
        self.variant = variant
        self.query = nn.Linear(dim, 128)
        self.fusion = nn.Sequential(
            nn.Linear(2 * dim + 8, 256), nn.ReLU(), nn.Dropout(0.1), nn.Linear(256, 128)
        )
        self.gate = (
            nn.Sequential(nn.Linear(2 * dim + 9, 64), nn.ReLU(), nn.Linear(64, 1))
            if variant in ("gate", "adaptive")
            else None
        )

    def forward(self, x):
        c, ctx, q, pos, sim = (
            x["crop"],
            x["context"],
            x["query"],
            x["position"],
            x["similarity"],
        )
        if self.variant == "crop":
            g = torch.zeros_like(sim)
        elif self.variant == "fixed":
            g = torch.ones_like(sim)
        else:
            signal = sim if self.variant == "adaptive" else torch.zeros_like(sim)
            g = torch.sigmoid(
                self.gate(torch.cat([q.expand_as(c), c, pos, signal], -1))
            )
        h = F.normalize(self.fusion(torch.cat([c, g * ctx, pos], -1)), dim=-1)
        query = F.normalize(self.query(q), dim=-1)
        return (h * query).sum(-1) / 0.07


def geometry(boxes):
    b = torch.tensor(boxes, dtype=torch.float32)
    wh = b[:, 2:] - b[:, :2]
    return torch.cat([b, (b[:, :2] + b[:, 2:]) / 2, wh], 1)


def similarity(crop, boxes):
    b = torch.tensor(boxes)
    lt = torch.maximum(b[:, None, :2], b[None, :, :2])
    rb = torch.minimum(b[:, None, 2:], b[None, :, 2:])
    inter = (rb - lt).clamp(min=0).prod(-1)
    area = (b[:, 2:] - b[:, :2]).prod(-1)
    iou = inter / (area[:, None] + area[None, :] - inter).clamp(min=1e-8)
    eligible = iou < 0.9  # ignore self and nearly duplicated candidate boxes
    s = (crop @ crop.T).masked_fill(~eligible, -2)
    return torch.where(eligible.any(1), s.max(1).values, torch.zeros(len(b))).unsqueeze(
        1
    )
