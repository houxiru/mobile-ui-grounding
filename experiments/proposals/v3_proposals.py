"""Compare proposal geometry to original supplied boxes; these are NOT detector ground truth."""

import argparse
import math
from pathlib import Path

from experiments.proposals.robust_data import centers, dedup_indices, iou, read
from experiments.proposals.robust_train import save_csv


def summarize(reference, manifest, out):
    refs = {r["id"]: r for r in read(reference)}
    records = []
    for r in read(manifest):
        original = refs[r["id"]]["variants"]["clean"]["boxes"]
        for name, v in r["variants"].items():
            boxes = v["boxes"]
            matches = []
            shifts = []
            scales = []
            for b in boxes:
                j = max(range(len(original)), key=lambda j: iou(b, original[j]))
                a = original[j]
                matches.append(iou(b, a))
                c, d = centers([b, a])
                shifts.append(math.dist(c, d))
                scales.append(
                    abs(
                        math.log(
                            ((b[2] - b[0]) * (b[3] - b[1]))
                            / ((a[2] - a[0]) * (a[3] - a[1]))
                        )
                    )
                )
            n = len(boxes)
            records.append(
                dict(
                    id=r["id"],
                    variant=name,
                    n_candidates=n,
                    covered=int(any(v["positive"])),
                    near_duplicate_fraction=(
                        1 - len(dedup_indices(boxes)) / n if n else 0
                    ),
                    mean_best_reference_iou=sum(matches) / n if n else None,
                    fraction_best_iou_below_half=(
                        sum(x < 0.5 for x in matches) / n if n else None
                    ),
                    mean_center_shift=sum(shifts) / n if n else None,
                    mean_abs_log_area_ratio=sum(scales) / n if n else None,
                )
            )
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    save_csv(out, records)
    print(
        "Proposal diagnostics:",
        out,
        "(reference-box agreement, NOT detector precision/recall)",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--reference", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    summarize(a.reference, a.manifest, a.out)
