"""Run the fixed-candidate grounding experiments from the repository root."""

import argparse
import os
import subprocess
import sys

from grounding.data import images, prepare
from grounding.io import read, sha, write
from grounding.keys import digest
from grounding.paths import RANKING, ROOT


def run(module, *args):
    command = [sys.executable, "-m", module, *map(str, args)]
    print(" ".join(command), flush=True)
    subprocess.run(command, check=True, cwd=ROOT)


def splits():
    source = RANKING / "source_preparation"
    prepare(source, 2000, 300)
    train, dev = [
        sorted(
            read(source / f"{split}.json"),
            key=lambda row: digest(["pilot-v2", row["id"]]),
        )
        for split in ("train", "val")
    ]
    data = RANKING / "data"
    for name, rows in [
        ("train", train),
        ("train_2000", train),
        ("train_200", train[:200]),
        ("val", dev),
        ("val_old50", dev[:50]),
    ]:
        write(data / f"{name}.json", rows)
    for name, expected in read(ROOT / "configs/manifests.json").items():
        path = (source if name == "test.json" else data) / name
        if sha(path) != expected:
            raise ValueError(f"Source annotations or split selection differ: {path}")


def features():
    import easyocr

    images(RANKING / "data")
    write(RANKING / "images_complete.json", {"all_images_present": True})
    reader = easyocr.Reader(["en"], gpu=True, verbose=False)
    from pathlib import Path

    for name, expected in read(ROOT / "configs/ocr.json")["weights_sha256"].items():
        if sha(Path(reader.model_storage_directory) / name) != expected:
            raise ValueError(f"Unexpected EasyOCR weights: {name}")
    del reader
    run("experiments.ranking.encode_crops")
    for worker in (0, 1):
        run("experiments.ranking.ocr", "--worker", worker)
    run("experiments.ranking.encode_ocr")


def ranking():
    from experiments.ranking.settings import PROTOCOL

    for size in PROTOCOL["train_sizes"]:
        for seed in PROTOCOL["seeds"]:
            for method in PROTOCOL["methods"]:
                run(
                    "experiments.ranking.train",
                    "--train-size",
                    size,
                    "--seed",
                    seed,
                    "--method",
                    method,
                )
    run("experiments.ranking.summarize")


def context():
    from experiments.context.settings import PROTOCOL
    from grounding.paths import CONTEXT

    CONTEXT.mkdir(parents=True, exist_ok=True)
    run("experiments.context.features")
    run("experiments.context.checks")
    for seed in PROTOCOL["seeds"]:
        for method in PROTOCOL["methods"]:
            run("experiments.context.train", "--method", method, "--seed", seed)
    run("experiments.context.strata")
    run("experiments.context.summarize")


def baselines():
    run("experiments.evaluation.local_ocr")
    run("experiments.evaluation.summarize_local")
    run("experiments.lexical.run")


def held_out():
    run("experiments.evaluation.score", "lock")
    run("experiments.evaluation.restore_images")
    for worker in (0, 1):
        run("experiments.evaluation.ocr", worker)
    run("experiments.evaluation.features")
    run("experiments.evaluation.score", "score")


if __name__ == "__main__":
    stages = {
        "check": lambda: run("experiments.ranking.checks"),
        "splits": splits,
        "features": features,
        "ranking": ranking,
        "context": context,
        "baselines": baselines,
        "test": held_out,
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stages",
        choices=stages,
        nargs="+",
        metavar="STAGE",
        help="one or more of " + ", ".join(stages),
    )
    args = parser.parse_args()
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(name, "2")
    for stage in args.stages:
        stages[stage]()
