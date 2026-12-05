"""Paired diagnostic comparison on common query IDs; never combine unlike denominators."""

import argparse
import csv
from pathlib import Path

from experiments.proposals.robust_train import save_csv


def compare(before, after, out):
    def read(p):
        with open(p) as f:
            return list(csv.DictReader(f))

    a = read(before)
    b = read(after)
    base = {(r["id"], r["variant"]): r for r in a}
    clean = {r["id"]: r for r in a if r["variant"] == "clean"}
    rows = []
    for name in dict.fromkeys(r["variant"] for r in b):
        pairs = [
            (base.get((r["id"], name), clean.get(r["id"])), r)
            for r in b
            if r["variant"] == name
        ]
        pairs = [(x, y) for x, y in pairs if x is not None]
        if not pairs:
            continue
        n = len(pairs)
        covered = [(x, y) for x, y in pairs if int(y["covered"])]
        rows.append(
            dict(
                variant=name,
                n=n,
                before_accuracy=sum(int(x["correct"]) for x, y in pairs) / n,
                after_accuracy=sum(int(y["correct"]) for x, y in pairs) / n,
                after_coverage=sum(int(y["covered"]) for x, y in pairs) / n,
                missing_target=sum(not int(y["covered"]) for x, y in pairs),
                covered_but_wrong=sum(
                    int(y["covered"]) and not int(y["correct"]) for x, y in pairs
                ),
                correct_to_wrong=sum(
                    int(x["correct"]) and not int(y["correct"]) for x, y in pairs
                ),
                wrong_to_correct=sum(
                    not int(x["correct"]) and int(y["correct"]) for x, y in pairs
                ),
                before_on_after_covered=(
                    sum(int(x["correct"]) for x, y in covered) / len(covered)
                    if covered
                    else None
                ),
                after_on_after_covered=(
                    sum(int(y["correct"]) for x, y in covered) / len(covered)
                    if covered
                    else None
                ),
            )
        )
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    save_csv(out, rows)
    for r in rows:
        print(r)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--before", required=True)
    p.add_argument("--after", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    compare(a.before, a.after, a.out)
