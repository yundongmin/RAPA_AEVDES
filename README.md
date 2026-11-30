# AEVDES · Audio-Visual Empathy Classification

Audio-visual classification of empathy responses from virtual-human interviews. We took the RAVDESS-style AV emotion recognition setup as a starting point and checked how well it transfers to multi-label empathy type classification on free-response Korean speech.

This repo has the feature-based evaluation pipeline used in the model validation stage, cleaned up so it can run locally without the original research environment. Initial analysis covers 244 utterances from 29 participants; the full data collection is still ongoing.

## Pipeline

```mermaid
flowchart LR
    A[Audio] --> B[eGeMAPS]
    A --> C[ADV scores]
    V[Video] --> D[YuNet landmarks]
    D --> E[Local face geometry]
    B --> F[Weighted logistic regression]
    C --> F
    E --> F
    F --> G[Class-wise late fusion]
    G --> H[Empathy 03 / 04 / 05]
```

The final AV recipe uses acoustic functionals and eye-aligned facial geometry for labels 03 and 05; label 04 uses the pretrained arousal/dominance/valence (ADV) scores and static local geometry. Each branch is trained independently. The fusion weights were selected during development, rather than fixed before the entire study.

| Label | Audio score | Video score |
|---|---|---|
| 03 | eGeMAPS · 0.50 | Local geometry · 0.50 |
| 04 | ADV · 0.75 | Local mean geometry · 0.25 |
| 05 | eGeMAPS · 0.50 | Local geometry · 0.50 |

## Evaluation protocol

- Participant-disjoint TRAIN / VAL / TEST partitions.
- Five outer GroupKFold folds on TRAIN; four inner grouped folds for regularization and decision thresholds.
- Imputation and scaling fitted within each training fold. Per-label positive weights are bounded to [1, 4].
- Pooled out-of-fold (OOF) predictions for development metrics, with an all-positive baseline.
- Fit the selected recipe on all TRAIN participants, serialize coefficients and thresholds to JSON, then score held-out partitions without refitting.
- Learning curves compare nested participant subsets on identical outer validation groups. Full-size fits are reused.

## Initial study results

| Partition | Participants | Utterances | Macro F1 (tuned) | mAP |
|---|---:|---:|---:|---:|
| TRAIN OOF | 20 | 167 | 0.6438 | 0.6366 |
| VAL | 4 | 36 | not recorded here | 0.4767 |
| TEST | 5 | 41 | 0.5685 | 0.5808 |

OOF scores were used during development and are not an independent final estimate. The exploratory target was roughly 0.55 on both metrics; the AV model fell short of that on the independent TEST set. TEST all-positive baseline was Macro F1 0.6432 / mAP 0.4984. Ranking improved over the baseline, but hard classification (F1) did not. Numbers come from the v61 development log and earlier v65/v73 holdout summaries, not from the synthetic demo. See [evaluation notes](docs/evaluation.md) for details.

## Quick start

Python 3.11+ is sufficient for the feature-only workflow. No GPU, private data, or external model downloads are required for the demo.

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -e ".[test]"
python examples/make_demo.py --out demo
python -m aevdes.cli audit --manifest demo/manifest.csv
python -m aevdes.cli oof --manifest demo/manifest.csv --features demo/features --out runs/demo/oof.json
python -m aevdes.cli compare --manifest demo/manifest.csv --features demo/features --out runs/demo/compare.json
python -m aevdes.cli freeze --manifest demo/manifest.csv --features demo/features --out runs/demo/model.json
python -m aevdes.cli evaluate --manifest demo/manifest.csv --features demo/features --lock runs/demo/model.json --split VAL --out runs/demo/val.json
python -m aevdes.cli evaluate --manifest demo/manifest.csv --features demo/features --lock runs/demo/model.json --split TEST --out runs/demo/test.json
python -m pytest -q
```

The demo generates synthetic vectors solely to exercise the software. Its metrics have no research meaning. Output files are not overwritten; use a new run directory for each run.

## Using local research data

See [data format and feature extraction](docs/data.md). A cache adapter is provided for the original v52/v55b/v60 feature files and the v64/v65 held-out cache layout. The optional media extraction entry point requires FFmpeg, FFprobe, the external YuNet ONNX model and the original EfficientFace model source/checkpoint. Neither the external assets nor the participant recordings are included.

```bash
python -m aevdes.cli curve --manifest data/manifest.csv --features features --out runs/curve.json
```

The historical learning-curve configuration expects 20 TRAIN participants. It uses 4, 8, 12 and 16 participants per outer fit partition, with five random subset orders (one distinct full-size condition).

## Data quality and model selection

The research collected multiple sensor streams. The final classifier in this repository uses only audio and video. The added QC commands are public reconstructions of the file-level checks, not the original private scripts. They never modify a source file or automatically change labels.

```bash
python -m aevdes.qc av --manifest data/manifest.csv --media-root data/media --out qc_reports/av.json
python -m aevdes.qc physio --eeg data/eeg --bpm-gsr data/bpm_gsr --out qc_reports/physio.json
python -m aevdes.qc recover --source data/media/source.mp4 --start 12.0 --end 19.5 --out recovered/example
python -m aevdes.cli compare --manifest data/manifest.csv --features features --out runs/compare.json
```

The comparison command uses only TRAIN feature files, sharing the same grouped inner and outer splits across candidate recipes. It is an exploratory comparison, not an automatic update to the locked model. See [quality control](docs/quality_control.md) and [evaluation](docs/evaluation.md). Keep all reports private: they can contain identifiers, paths and hashes.

## Repository layout

```text
aevdes/
  data.py          # Manifest checks, feature alignment, legacy cache conversion
  features.py      # Audio windows, face geometry, ADV encoder primitives
  extract.py       # Optional local media extraction
  model.py         # Weighted classifiers, fusion, metrics and JSON inference
  experiment.py    # Grouped evaluation, model freeze and learning curve
  cli.py           # Command-line interface
  comparison.py    # Shared-fold fixed-recipe comparison
  qc.py            # AV and sensor QC, manual segment recovery
examples/
  make_demo.py     # Synthetic feature fixture
docs/
  data.md
  evaluation.md
  quality_control.md
tests/
  test_pipeline.py
  test_qc.py
  test_comparison.py
```

## Scope and release status

The core model is a portable refactoring of the historical AV feature and classifier experiments (v51/v52/v55b/v59/v60/v61/v62/v63.1/v64/v65). It is not a full reproduction of the original RAVDESS IA1 training experiment. The historical dataset, split files, model lock, feature cache and original extraction environment are not distributed. Exact parity with the private study has not been established for this refactored release. The feature-only synthetic workflow and reconstructed QC have local tests; raw-media extraction needs the original external assets and environment.

Participant recordings, transcripts, labels, identifying metadata, and checkpoints are excluded. Permission to redistribute research assets must be obtained separately. No open-source license is granted here; confirm institutional rights before choosing a license or making the repository public.
