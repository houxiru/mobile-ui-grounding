from grounding.io import ensure_protocol, read, save_csv, sha, write
from grounding.paths import RANKING as HERE
from grounding.paths import RANKING as SOURCE
from grounding.paths import ROOT

PROTOCOL = read(ROOT / "configs/ranking.json")


def init_protocol():
    ensure_protocol(HERE, PROTOCOL)
