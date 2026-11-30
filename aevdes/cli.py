"""Command-line entry point. Outputs are local and never overwrite a report."""
import argparse
import json
from pathlib import Path
from .data import load_split, read_manifest, sha256, export_legacy_cache
from .experiment import evaluate_oof, freeze, learning_curve
from .model import predict_locked, metrics
from .comparison import compare_models
import numpy as np


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write('\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['audit', 'oof', 'freeze', 'evaluate', 'curve', 'export-cache', 'compare'])
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--features', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--lock', type=Path)
    parser.add_argument('--split', choices=['VAL', 'TEST'], default='VAL')
    parser.add_argument('--legacy-qc', type=Path)
    args = parser.parse_args()
    if args.command == 'audit':
        rows = read_manifest(args.manifest)
        for split in ('TRAIN', 'VAL', 'TEST'):
            r = [r for r in rows if r['split'] == split]
            print(f'{split}: {len(r)} utterances / {len({a["participant"] for a in r})} participants')
        print('Manifest SHA-256:', sha256(args.manifest))
        return
    if args.command == 'export-cache':
        if args.legacy_qc is None or args.out is None:
            parser.error('export-cache requires --legacy-qc and --out')
        export_legacy_cache(args.manifest, args.legacy_qc, args.out)
        return
    if args.features is None or args.out is None:
        parser.error('--features and --out are required')
    if args.out.exists():
        raise FileExistsError(args.out)
    if args.command == 'evaluate':
        if args.lock is None:
            parser.error('evaluate requires --lock')
        lock = json.loads(args.lock.read_text(encoding='utf-8'))
        if lock['manifest_sha256'] != sha256(args.manifest):
            raise ValueError('Manifest differs from the locked split')
        for sid, digest in lock['train_cache_sha256'].items():
            if sha256(args.features / (sid + '.npz')) != digest:
                raise ValueError('TRAIN feature cache changed after freeze')
        ctx, x = load_split(args.manifest, args.features, args.split)
        p = predict_locked(x, lock)
        result = dict(split=args.split, lock_sha256=sha256(args.lock), fixed=metrics(ctx['y'], p),
                      tuned=metrics(ctx['y'], p, lock['thresholds']),
                      all_positive=metrics(ctx['y'], np.ones_like(p)))
    else:
        ctx, x = load_split(args.manifest, args.features, 'TRAIN')
        if args.command == 'freeze':
            result = freeze(ctx, x)
            result['manifest_sha256'] = sha256(args.manifest)
            result['train_cache_sha256'] = {r['sample_id']: sha256(args.features / (r['sample_id'] + '.npz')) for r in ctx['train']}
        elif args.command == 'compare':
            result = compare_models(ctx, x)
            result['manifest_sha256'] = sha256(args.manifest)
            result['train_cache_sha256'] = {r['sample_id']: sha256(args.features / (r['sample_id'] + '.npz')) for r in ctx['train']}
        elif args.command == 'oof':
            result = evaluate_oof(ctx, x)
        else:
            result = learning_curve(ctx, x)
    write_json(args.out, result)
    print(f'Saved {args.out}')


if __name__ == '__main__':
    main()
