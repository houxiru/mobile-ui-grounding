"""Verify the reserved partition and restore its screenshots from the existing archive."""

import tarfile
from pathlib import Path

from PIL import Image

from experiments.evaluation.settings import OUT, SOURCE, TEST, read, sha, write


def main():
    rows = read(TEST)
    assert len(rows) == len({r["id"] for r in rows}) == 1540
    for split in ("train_2000", "val"):
        previous = read(SOURCE / f"data/{split}.json")
        for key in ("app", "screen", "id"):
            assert {r[key] for r in rows}.isdisjoint(r[key] for r in previous), (
                split,
                key,
            )
    screens = {r["screen"] for r in rows}
    folder = OUT / "images"
    folder.mkdir(exist_ok=True)
    wanted = {s for s in screens if not (folder / f"{s}.jpg").is_file()}
    with tarfile.open(SOURCE / "data/raw/unique_uis.tar.gz", "r|gz") as archive:
        for member in archive:
            if not wanted:
                break
            p = Path(member.name)
            if (
                member.isfile()
                and p.suffix.lower() in (".png", ".jpg", ".jpeg")
                and p.stem in wanted
            ):
                dst = folder / (p.stem + ".jpg")
                with archive.extractfile(member) as f, Image.open(f) as im:
                    im.convert("RGB").save(
                        dst.with_suffix(".tmp"), format="JPEG", quality=95
                    )
                dst.with_suffix(".tmp").replace(dst)
                wanted.remove(p.stem)
    assert not wanted, sorted(wanted)
    write(
        OUT / "split_audit.json",
        dict(
            queries=len(rows),
            apps=len({r["app"] for r in rows}),
            screens=len(screens),
            manifest_sha256=sha(TEST),
            train_dev_apps_screens_ids_disjoint=True,
            images={s: sha(folder / (s + ".jpg")) for s in sorted(screens)},
        ),
    )
    print("Verified and restored all", len(screens), "reserved screens", flush=True)


if __name__ == "__main__":
    main()
