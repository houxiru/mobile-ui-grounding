# Mobile UI Grounding

Given an Android screenshot, a written instruction, and a list of candidate boxes, the model ranks the boxes and returns the index of the intended element. A crop ranker uses frozen CLIP embeddings. A second network adjusts its scores using OCR text, word overlap, and the location of each text segment relative to the candidate.

## Results

Top-1 accuracy is averaged across seeds 42, 43, and 44. Training used 2,000 RefExp instructions. Development used 300 instructions, and the held-out evaluation used 1,540 instructions from 298 other apps.

| Model | Development | Held-out |
| --- | ---: | ---: |
| Crop ranker | 69.44% | 67.86% |
| Geometry control | 70.11% | 68.51% |
| Crop + lexical OCR match | 72.33% | — |
| Candidate-local OCR | 73.00% | — |
| Full OCR + layout | 76.00% | 74.22% |

The full model gained 5.71 percentage points over the geometry control on the held-out set. The paired 95% app-bootstrap interval was 4.56–6.88 points. Dashes mark development-only experiments. The [result tables](results/) include individual held-out runs, ablations, and paired comparisons.

## Installation

The experiments ran on Linux with Python 3.12, CUDA-enabled PyTorch 2.6, and an NVIDIA T4. Data preparation uses curl. The Rico archive is about 6.5 GB; allow additional space for extracted images, features, and checkpoints.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu124
python reproduce.py check
```

The check uses small synthetic tensors to exercise OCR retrieval, shared model initialization, score invariance under candidate reordering, and the fallback for candidates with no recognized text.

## Reproduce the experiments

Run these commands from the repository root. Outputs go under `artifacts/`. Set `UI_GROUNDING_ARTIFACTS` to an absolute path to use another disk. Use a fresh output directory for a new training run.

```bash
python reproduce.py splits features
python reproduce.py ranking context
python reproduce.py baselines
python reproduce.py test
```

| Stage | What it does |
| --- | --- |
| `splits` | Retrieves UIBert annotations and Rico app metadata, deduplicates records, partitions by app, and verifies the selected manifests against recorded SHA-256 digests. |
| `features` | Extracts training and development screenshots, verifies EasyOCR weights, and caches CLIP crop/query embeddings and up to 12 nearby OCR segments per candidate. |
| `ranking` | Trains the crop ranker, capacity control, and OCR-attention ranker on nested sets of 200 and 2,000 instructions. |
| `context` | Starts from the crop checkpoints, compares frozen and jointly trained heads, and builds the geometry and full-text controls. |
| `baselines` | Retrains the candidate-local head and fits the single-coefficient lexical matcher on training queries. Both are evaluated on development. |
| `test` | Records the checkpoint and source hashes, restores held-out screenshots, checks feature generation against development inputs, and scores the nine selected checkpoints. |

To inspect a single experiment or run optional diagnostics:

```bash
python -m experiments.ranking.train --help
python -m experiments.context.train --help
python -m experiments.context.sensitivity    # after the context stage
python -m experiments.proposals.test_v3      # synthetic proposal-robustness check
```

## Code layout

| Directory | Contents |
| --- | --- |
| `grounding/` | RefExp parsing, Rico image extraction, crop ranker, OCR retrieval, attention, and shared utilities |
| `experiments/ranking/` | Feature preparation and the initial candidate-ranking experiments |
| `experiments/context/` | Instruction-to-OCR matching, continuation training, and development diagnostics |
| `experiments/lexical/` | Distance-weighted word-matching baseline and paired comparisons |
| `experiments/evaluation/` | Candidate-local ablation, held-out feature checks, and scoring |
| `experiments/proposals/` | Earlier experiments with candidate perturbations, detector proposals, augmentation, and consistency training |
| `configs/` | Experiment settings, encoder revision, OCR weight hashes, and split digests |

The RefExp releases were pooled and repartitioned by app for these experiments. [Data and software credits](ATTRIBUTION.md) describe the sources and their terms.
