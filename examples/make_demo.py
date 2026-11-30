"""Create synthetic feature vectors; no real participants or research labels."""
import argparse
import csv
from pathlib import Path
import numpy as np


def make_demo(root):
    root = Path(root)
    cache = root / 'features'
    cache.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(42)
    rows = []
    for g in range(29):
        split = 'TRAIN' if g < 20 else 'VAL' if g < 24 else 'TEST'
        for j in range(4):
            sid = f'demo_{g:02d}_{j}'
            y = np.array([(g+j) % 2, (g+j) % 3 == 0, (g+2*j) % 4 < 2], dtype=int)
            blocks = {}
            for k, d in [('audio', 88), ('adv', 6), ('local_all', 18), ('local_mean', 6)]:
                v = rng.normal(size=d)
                v[:3] += y * 1.2
                blocks[k] = v.astype(np.float32 if k.startswith('local') else np.float64)
            np.savez_compressed(cache / (sid + '.npz'), **blocks)
            rows.append(dict(sample_id=sid, participant=f'demo_{g:02d}', split=split,
                             label_03=y[0], label_04=y[1], label_05=y[2]))
    with (root / 'manifest.csv').open('x', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--out', type=Path, default=Path('demo')); args = ap.parse_args()
    make_demo(args.out)
