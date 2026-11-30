# Data quality control

The QC utilities in `aevdes.qc` are public, non-destructive reconstructions of the historical research workflow. They are not the original v05/v11/v28 or physiological QC scripts. The original participant recordings, manifests, annotations and reports are private. Historical counts are retained in documentation, not hard-coded as outputs.

## AV inspection

Requires FFmpeg and FFprobe on PATH. The manifest must contain the usual `sample_id`, `participant`, `split`, `label_03`–`label_05` fields plus `audio_path` and `video_path`, relative to `--media-root`. The audit checks stream presence, duration differences, SHA-256 duplicate audio and peak levels for both media tracks when present. Identical audio across partitions is flagged in the duplicate list. Defaults (1 second duration difference, -80 dB peak) are configurable public review thresholds, not validated historical exclusion rules.

```bash
python -m aevdes.qc av --manifest data/manifest.csv --media-root data/media --out qc_reports/av.json
```

Records include flags and inspection errors. A duplicate hash detects identical bytes, not all semantically identical recordings. A matching duration is not proof of synchronization. Low peak is a review candidate, not proof of no meaningful speech. No sample is automatically removed, relabelled, or moved between partitions. Use the report locally to document exclusion decisions and retain the original data. In a locked experiment do not use TEST QC to tune the model or retroactively select easier evaluation samples.

## Physiological CSV inspection

```bash
python -m aevdes.qc physio --eeg data/eeg --bpm-gsr data/bpm_gsr --out qc_reports/physio.json
```

Use separate roots containing the relevant comma-delimited UTF-8 CSV exports (BPM/GSR share a file). Counts distinguish nonblank data rows, empty files, and unreadable files. Numeric channels named `Ch1`, `Ch2`, etc., `BPM`, or `GSR` are checked for constant/near-constant numeric values (`--flat-tolerance`, default exact constancy). Check actual device headers and units before interpreting flags. This is a file-level record-presence check, not an assessment of physiological accuracy or clinical validity.

Historical first-pass QC recorded 99/111 EEG and 58/72 combined BPM/GSR CSVs with data rows (157/183 total, 85.8%); 26 had headers only. Twelve EEG Ch6 flat-channel cases were marked for review. These historical figures were taken from prior QC summaries; the new utility has not re-scanned the private dataset. Physiological signals are not inputs to the AV classifier.

## Manual segment recovery

```bash
python -m aevdes.qc recover --source data/media/source.mp4 --start 12.0 --end 19.5 --out recovered/example
```

Use reviewed start/end seconds from the source recording. Writes a new MP4 and a PCM WAV extracted from that segment, plus a local provenance report with hashes, durations, peak levels and timestamps. Source media is untouched and the destination must not exist. FFmpeg must support libx264 and AAC. Failed jobs can leave a partial destination; inspect it before retrying in a fresh directory. Verify recovered speech, segment boundaries and synchronization manually before linking a new pair to a manifest. The portable recovery output format and cut procedure are not asserted to reproduce the historical MP3/MP4 files byte-for-byte.

Historically, a silent participant's segmented files were recovered from an original recording (10 distinct utterances). No real recording or timestamp mapping is distributed here.

## Privacy

All commands run locally. Do not upload QC reports, hashes of private media, paths, manifests, raw data, or recovery outputs. `.gitignore` covers the suggested local output locations; inspect `git status` before publishing. Original files, label mappings and split decisions stay under researcher control.
