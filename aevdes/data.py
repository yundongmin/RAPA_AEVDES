"""Validate participant-level partitions and align cached features by utterance ID."""
import csv
import hashlib
import re
from pathlib import Path
import numpy as np
from .model import LABELS, KEYS, DIMS


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_manifest(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        required = {'sample_id', 'participant', 'split', *LABELS}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f'Missing manifest fields: {required - set(reader.fieldnames or [])}')
        rows = sorted(reader, key=lambda r: r['sample_id'])
    ids, participants = set(), {}
    for row in rows:
        sid, group, split = (row[k] for k in ('sample_id', 'participant', 'split'))
        if not re.fullmatch(r'[A-Za-z0-9_-]+', sid) or sid in ids:
            raise ValueError('Invalid or duplicate sample ID')
        if not group or split not in ('TRAIN', 'VAL', 'TEST'):
            raise ValueError('Invalid participant/split')
        if participants.setdefault(group, split) != split:
            raise ValueError('Participant appears in multiple partitions')
        ids.add(sid)
    if not rows:
        raise ValueError('Empty manifest')
    return rows


def load_split(manifest, cache, split):
    rows = [r for r in read_manifest(manifest) if r['split'] == split]
    if not rows:
        raise ValueError(f'Empty {split} split')
    y = np.array([[int(r[k]) for k in LABELS] for r in rows])
    if not np.isin(y, [0, 1]).all():
        raise ValueError('Labels must be binary')
    features = {k: [] for k in KEYS}
    for r in rows:
        with np.load(Path(cache) / (r['sample_id'] + '.npz'), allow_pickle=False) as z:
            for k, d in zip(KEYS, DIMS):
                v = z[k]
                if v.shape != (d,) or v.dtype not in (np.float32, np.float64) or np.isinf(v).any():
                    raise ValueError(f'Invalid feature: {r["sample_id"]}/{k}')
                features[k].append(v)
    x = {k: np.stack(v) for k, v in features.items()}
    if split == 'TRAIN' and any(not np.isfinite(v).any(axis=0).all() for v in x.values()):
        raise ValueError('All-missing training feature column')
    return dict(train=rows, y=y, groups=np.array([r['participant'] for r in rows])), x


def export_legacy_cache(manifest, root, out):
    """Convert existing v52/v55b/v60 caches; does not verify historical provenance."""
    root, out = Path(root), Path(out)
    rows = read_manifest(manifest)
    out.mkdir(parents=True, exist_ok=False)
    for row in rows:
        sid, split = row['sample_id'], row['split']
        if split == 'TRAIN':
            paths = [root / d / 'features' / (sid + '.npz') for d in (
                'IA1_AEVDES_v52_egemaps', 'IA1_AEVDES_v60_emotion_audio', 'IA1_AEVDES_v55b_full_visual_geometry')]
        else:
            stage = 'IA1_AEVDES_v64_locked_VAL' if split == 'VAL' else 'IA1_AEVDES_v65_locked_TEST'
            phase = split.lower()
            candidates = list((root / stage).glob(f'*/{sid}/audio.npz'))
            if len(candidates) != 1:
                raise ValueError(f'Expected one {phase} cache for {sid}; use manual NPZ export if layout differs')
            d = candidates[0].parent
            paths = [d / k for k in ('audio.npz', 'emotion.npz', 'video.npz')]
        with np.load(paths[0], allow_pickle=False) as a, np.load(paths[1], allow_pickle=False) as b, np.load(paths[2], allow_pickle=False) as c:
            geom = c['geometry'][0].astype(np.float32)
            features = dict(audio=a['feature'].astype(np.float64), adv=b['adv'].astype(np.float64),
                            local_all=geom[np.r_[4:10, 14:20, 24:30]], local_mean=geom[4:10])
        for k, n in zip(KEYS, DIMS):
            if features[k].shape != (n,) or np.isinf(features[k]).any():
                raise ValueError(f'Invalid cache shape/value: {sid}/{k}')
        np.savez_compressed(out / (sid + '.npz'), **features)
