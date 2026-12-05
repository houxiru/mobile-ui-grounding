"""Download annotations, make app-disjoint splits, and extract actual RICO images."""

import argparse
import csv
import hashlib
import json
import math
import random
import struct
import subprocess
import tarfile
from pathlib import Path

BASE = "https://raw.githubusercontent.com/google-research-datasets/uibert/main/ref_exp/"
RICO = "https://storage.googleapis.com/crowdstf-rico-uiuc-4540/rico_dataset_v0.1/"


def download(url, dest):
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        return
    part = Path(str(dest) + ".part")
    subprocess.run(
        [
            "curl",
            "--fail",
            "--location",
            "--retry",
            "3",
            "--continue-at",
            "-",
            "--output",
            str(part),
            url,
        ],
        check=True,
    )
    part.rename(dest)


def var(b, i):
    v = s = 0
    while i < len(b) and s < 70:
        x = b[i]
        i += 1
        v |= (x & 127) << s
        if x < 128:
            return v, i
        s += 7
    raise ValueError("Invalid protobuf varint")


def fields(b):
    i = 0
    while i < len(b):
        tag, i = var(b, i)
        n, w = tag >> 3, tag & 7
        if w == 0:
            v, i = var(b, i)
        else:
            if w == 2:
                size, i = var(b, i)
            elif w in (1, 5):
                size = {1: 8, 5: 4}[w]
            else:
                raise ValueError(f"Unsupported wire type {w}")
            if i + size > len(b):
                raise ValueError("Truncated protobuf")
            v = b[i : i + size]
            i += size
        yield n, w, v


def example(b):
    features = next(v for n, w, v in fields(b) if n == 1)
    out = {}
    for _, _, entry in fields(features):
        e = {n: v for n, w, v in fields(entry)}
        key = e[1].decode()
        kind, _, lst = next(fields(e[2]))
        vs = []
        for n, w, v in fields(lst):
            if kind == 1:
                vs.append(v.decode("utf8"))
            elif kind == 2:
                vs.extend(struct.unpack("<" + "f" * (len(v) // 4), v))
            elif kind == 3:
                if w == 0:
                    vs.append(v)
                else:
                    i = 0
                    while i < len(v):
                        z, i = var(v, i)
                        vs.append(z)
        out[key] = vs
    return out


def records(path):
    import google_crc32c

    def crc(b):
        c = google_crc32c.value(b)
        return (((c >> 15) | (c << 17)) + 0xA282EAD8) & 0xFFFFFFFF

    with open(path, "rb") as f:
        while h := f.read(12):
            if len(h) != 12 or crc(h[:8]) != struct.unpack("<I", h[8:])[0]:
                raise ValueError("Bad TFRecord header CRC")
            size = struct.unpack("<Q", h[:8])[0]
            b = f.read(size)
            tail = f.read(4)
            if (
                len(b) != size
                or len(tail) != 4
                or crc(b) != struct.unpack("<I", tail)[0]
            ):
                raise ValueError("Bad TFRecord data CRC")
            yield example(b)


def prepare(root, max_train, max_val):
    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    download(RICO + "ui_details.csv", raw / "ui_details.csv")
    with open(raw / "ui_details.csv") as f:
        apps = {r["UI Number"]: r["App Package Name"] for r in csv.DictReader(f)}
    splits = {k: [] for k in ("train", "val", "test")}
    seen = set()
    skipped = 0
    singleton = 0
    for source in ("train", "dev", "test"):
        path = raw / (source + ".tfrecord")
        download(BASE + path.name, path)
        for r in records(path):
            sid = r["image/id"][0]
            app = apps.get(sid)
            if not app:
                skipped += 1
                continue
            boxes = list(
                map(
                    list,
                    zip(
                        *(
                            r["image/object/bbox/" + k]
                            for k in ("xmin", "ymin", "xmax", "ymax")
                        )
                    ),
                )
            )
            y = int(r["image/ref_exp/label"][0])
            query = r["image/ref_exp/text"][0]
            assert 0 <= y < len(boxes)
            assert all(
                all(math.isfinite(v) and 0 <= v <= 1 for v in b)
                and b[0] < b[2]
                and b[1] < b[3]
                for b in boxes
            )
            if len(boxes) < 2:
                singleton += 1
                continue
            key = json.dumps([sid, query, boxes, y])
            if key in seen:
                continue
            seen.add(key)
            h = int(hashlib.sha256(("42:" + app).encode()).hexdigest()[:8], 16) / 2**32
            split = "train" if h < 0.8 else "val" if h < 0.9 else "test"
            splits[split].append(
                dict(
                    id=hashlib.sha256(key.encode()).hexdigest()[:20],
                    screen=sid,
                    app=app,
                    query=query,
                    boxes=boxes,
                    target=y,
                )
            )
    full = {k: len(v) for k, v in splits.items()}
    for k, limit in [("train", max_train), ("val", max_val)]:
        splits[k].sort(key=lambda r: r["id"])
        random.Random(42).shuffle(splits[k])
        if limit:
            splits[k] = splits[k][:limit]
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        assert not ({r["app"] for r in splits[a]} & {r["app"] for r in splits[b]})
        assert not ({r["screen"] for r in splits[a]} & {r["screen"] for r in splits[b]})
    for k, rs in splits.items():
        (root / (k + ".json")).write_text(json.dumps(rs))
    audit = dict(
        full_split_counts=full,
        selected_counts={k: len(v) for k, v in splits.items()},
        unmapped_records=skipped,
        excluded_singletons=singleton,
        split_seed=42,
        annotation_sha256={
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in raw.glob("*.tfrecord")
        },
    )
    (root / "audit.json").write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit, indent=2))


def images(root):
    from PIL import Image

    wanted = {
        r["screen"]
        for s in ("train", "val")
        for r in json.loads((root / (s + ".json")).read_text())
    }
    out = root / "images"
    out.mkdir(exist_ok=True)
    wanted -= {p.stem for p in out.glob("*.jpg")}
    if wanted:
        archive = root / "raw/unique_uis.tar.gz"
        print(
            "Downloading approximately 6.5 GB of RICO; allow at least 12 GB free disk.",
            flush=True,
        )
        download(RICO + "unique_uis.tar.gz", archive)
        with tarfile.open(archive, "r|gz") as tar:
            for member in tar:
                name = Path(member.name)
                if (
                    member.isfile()
                    and name.suffix.lower() in (".jpg", ".jpeg", ".png")
                    and name.stem in wanted
                ):
                    with tar.extractfile(member) as src, Image.open(src) as im:
                        im.convert("RGB").save(out / (name.stem + ".jpg"), quality=95)
                    wanted.remove(name.stem)
                    if len(wanted) % 100 == 0:
                        print("Screens remaining:", len(wanted), flush=True)
                    if not wanted:
                        break
    if wanted:
        raise RuntimeError(
            f"Could not find images for {len(wanted)} selected screens: {sorted(wanted)[:10]}"
        )
    print("All selected train/validation screenshots are available.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["prepare", "images"])
    p.add_argument("--root", default="data")
    p.add_argument("--max-train", type=int, default=2000)
    p.add_argument("--max-val", type=int, default=300)
    a = p.parse_args()
    root = Path(a.root)
    root.mkdir(parents=True, exist_ok=True)
    if a.stage == "prepare":
        prepare(root, a.max_train, a.max_val)
    else:
        images(root)
