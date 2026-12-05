import torch
from torch import nn

from grounding.attention import ContextRanker


class AlignedHead(nn.Module):
    def __init__(self, use_text):
        super().__init__()
        self.use_text = use_text
        self.attention = nn.Sequential(nn.Linear(32, 32), nn.GELU(), nn.Linear(32, 1))
        self.score = nn.Sequential(nn.Linear(64, 32), nn.GELU(), nn.Linear(32, 1))
        self.gate = nn.Sequential(nn.Linear(64, 16), nn.GELU(), nn.Linear(16, 1))
        for layer in [self.attention[-1], self.score[-1]]:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        nn.init.zeros_(self.gate[-1].bias)

    def forward(self, x):
        evidence = x["evidence"]
        if not self.use_text:
            evidence = torch.cat(
                [torch.zeros_like(evidence[..., :7]), evidence[..., 7:]], -1
            )
        mask = x["ocr_mask"]
        logits = (
            evidence[..., 0] / 0.07
            + 4 * evidence[..., 1]
            + 2 * evidence[..., 2]
            + evidence[..., 7]
        )
        logits = logits + self.attention(evidence).squeeze(-1)
        weight = logits.masked_fill(~mask, -1e4).softmax(-1) * mask
        weight = weight / weight.sum(-1, keepdim=True).clamp_min(1e-12)
        mean = (weight[..., None] * evidence).sum(1)
        maximum = evidence.masked_fill(~mask[..., None], -1e4).max(1).values
        maximum = torch.where(
            mask.any(-1, keepdim=True), maximum, torch.zeros_like(maximum)
        )
        pooled = torch.cat([mean, maximum], -1)
        delta = (
            2
            * torch.tanh(self.score(pooled).squeeze(-1))
            * torch.sigmoid(self.gate(pooled).squeeze(-1))
        )
        return delta * mask.any(-1)


class ContinuationRanker(ContextRanker):
    def __init__(self, method, seed, parent_state):
        legacy = (
            "crop_adapter" if method.endswith("capacity") else "ocr_layout_attention"
        )
        super().__init__(legacy, head_seed=seed + 101)
        self.experiment_method = method
        if "aligned" in method:
            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(seed + 101)
                self.head = AlignedHead(method.endswith("_text"))
        base = {
            k.removeprefix("base."): v
            for k, v in parent_state.items()
            if k.startswith("base.")
        }
        self.base.load_state_dict(base, strict=True)
        self.frozen_base = method.startswith("frozen_")
        if self.frozen_base:
            self.base.requires_grad_(False)
            self.base.eval()

    def train(self, mode=True):
        super().train(mode)
        if self.frozen_base:
            self.base.eval()
        return self

    def forward(self, x):
        if "aligned" in self.experiment_method:
            base = self.base(x)
            return base if self.context_off else base + self.head(x)
        return super().forward(x)
