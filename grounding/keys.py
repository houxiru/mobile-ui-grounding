import hashlib
import json
import math


def digest(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest()


def image_key(screen, box):
    return digest([str(screen), box])


def query_key(text):
    return digest(["query", text])


def candidates_key(row):
    data = json.dumps([row["screen"], row["boxes"]]).encode()
    return hashlib.sha256(data).hexdigest()[:24]


def valid_box(box):
    return (
        len(box) == 4
        and all(math.isfinite(v) and 0 <= v <= 1 for v in box)
        and box[0] < box[2]
        and box[1] < box[3]
    )
