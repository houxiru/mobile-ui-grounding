import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = Path(os.environ.get("UI_GROUNDING_ARTIFACTS", ROOT / "artifacts")).resolve()
RANKING = ARTIFACTS / "ranking"
CONTEXT = ARTIFACTS / "context"
EVALUATION = ARTIFACTS / "evaluation"
