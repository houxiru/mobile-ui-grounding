from grounding.io import read, save_csv, sha, write
from grounding.paths import CONTEXT as EXPLORATION
from grounding.paths import EVALUATION as OUT
from grounding.paths import RANKING as SOURCE

TEST = SOURCE / "source_preparation/test.json"
METHODS = ("parent_crop", "frozen_aligned_geometry", "frozen_aligned_text")
SEEDS = (42, 43, 44)


def checkpoint(method, seed):
    if method == "parent_crop":
        return SOURCE / f"runs/n2000/crop_seed{seed}/best.pt"
    return EXPLORATION / f"runs/{method}_seed{seed}/best.pt"
