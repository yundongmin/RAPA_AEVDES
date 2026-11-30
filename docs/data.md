# Data and feature format

Keep all participant data outside version control. The following example is fictitious.

```csv
sample_id,participant,split,label_03,label_04,label_05,audio_path,video_path
sample_0001,group_001,TRAIN,1,0,1,audio/sample_0001.wav,video/sample_0001.mp4
```

`sample_id` is unique and restricted to letters, digits, underscores and hyphens. `participant` is a pseudonymous group ID. Each participant belongs to exactly one of TRAIN, VAL or TEST. Labels are independent binary indicators; more than one label may be positive. Relative media paths are needed only for raw extraction.

The feature directory contains one compressed NumPy file per utterance, named `<sample_id>.npz`, with these arrays:

| Key | Shape | Historical dtype | Meaning |
|---|---|---|---|
| `audio` | (88,) | float64 | eGeMAPSv02 functionals, finite mean across windows |
| `adv` | (6,) | float64 | Arousal/dominance/valence means and population SDs |
| `local_all` | (18,) | float32 | Six local facial features × mean/SD/adjacent motion |
| `local_mean` | (6,) | float32 | Mean of six local facial features |

Missing values use NaN; infinities are rejected. Historical video features use YuNet five-point landmarks, eye-aligned coordinates, 4 fps, and 640×384 padded frames. The local subset excludes global center, scale and roll. Frames with ambiguous multiple faces are skipped. The historical EfficientFace feature validity gate is retained during raw extraction. No face identification is performed.

## Import existing private caches

```bash
python -m aevdes.cli export-cache --manifest data/manifest.csv --legacy-qc /path/to/AEVDES_QC --out features
```

The adapter expects the original v52 eGeMAPS, v55b geometry, v60 ADV and v64/v65 evaluation feature layouts. It checks array shapes and rejects infinities, but does not replace the original manifest, feature provenance or environment checks. Use the historical scripts to verify the caches before conversion. If the layout has changed, export the four arrays directly using the format above.

## Optional raw extraction

Install compatible dependencies with `python -m pip install -e ".[media]"` and install FFmpeg/FFprobe separately. The original experiment used OpenCV 4.13.0. Supply the original IA1 model source checkout (including `models/multimodalcnn.py` and `forward_features`) and the expected EfficientFace checkpoint. The extractor checks the checkpoint digest. The ADV encoder is loaded at the revision recorded in `aevdes/features.py`; only model weights are downloaded, not participant media.

```bash
python -m aevdes.extract --manifest data/manifest.csv --media-root data --out features --split TRAIN --device cuda --yunet checkpoints/face_detection_yunet_2023mar.onnx --repo /path/to/multimodal-emotion-recognition --checkpoint checkpoints/EfficientFace_Trained_on_AffectNet7.pth.tar --limit 1
```

Omit `--limit` for full extraction into a fresh destination. To resume a partial extraction, use a manifest containing only the remaining rows (retain the original complete manifest for evaluation) or use the original cache-aware extraction scripts. Run held-out extraction separately only after the protocol has been fixed. This optional module has passed import/help checks but has not been run with actual recordings or external checkpoints in the release environment.
