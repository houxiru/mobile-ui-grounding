"""Label-free diagnostic strata, fixed before inspecting new model predictions."""

import re

import torch

from experiments.context.features import query_flags
from experiments.context.settings import HERE, SOURCE, read, save_csv, write

RULES = {
    "spatial_relation": "query contains explicit left/right-of, above/below, or near/next-to/beside expressions",
    "ocr_lexical_overlap": "at least one retrieved valid OCR slot has nonzero train-IDF-weighted query word overlap",
    "numeric_query": "query has at least one all-digit token",
    "appearance_query": "query contains a listed color/shape word",
    "many_candidates": "at least 20 original candidates",
    "note": "Overlapping categories assigned by query patterns and OCR overlap.",
}


def main():
    evidence = torch.load(HERE / "aligned_evidence.pt", weights_only=True)
    rows = []
    for r in read(SOURCE / "data/val.json"):
        flags = query_flags(r["query"])
        rows.append(
            {
                "id": r["id"],
                "app": r["app"],
                "query": r["query"],
                "spatial_relation": int(flags[:5].any()),
                "ocr_lexical_overlap": int((evidence[r["id"]][..., 1] > 0).any()),
                "numeric_query": int(flags[6]),
                "appearance_query": int(
                    bool(
                        re.search(
                            r"\b(red|green|blue|yellow|black|white|gray|grey|orange|purple|pink|circle|circular|square|round|triangle|rectangular)\b",
                            r["query"].lower(),
                        )
                    )
                ),
                "many_candidates": int(len(r["boxes"]) >= 20),
            }
        )
    save_csv(HERE / "diagnostic_strata.csv", rows)
    write(HERE / "diagnostic_strata_rules.json", RULES)
    print("Fixed diagnostic strata", len(rows))


if __name__ == "__main__":
    main()
