"""Exploratory grouped CV, learning curves, and frozen holdout evaluation."""
import numpy as np
from sklearn.model_selection import GroupKFold
from .model import (KEYS, LABELS, W, fold_scores, metrics, get_thresholds,
                    choose, fit_block, predict_split, predict_locked, fuse)


def outer_folds(ctx):
    y, g = ctx['y'], ctx['groups']
    return list(GroupKFold(5).split(y, y, g))


def evaluate_oof(ctx, x, folds=None):
    y = ctx['y']
    p, thresholds = np.full(y.shape, np.nan), np.full(y.shape, np.nan)
    seen = np.zeros(len(y), dtype=int)
    details = []
    for k, (fit, hold) in enumerate(outer_folds(ctx) if folds is None else folds, 1):
        pi, po, settings = fold_scores(ctx, x, fit, hold)
        p[hold], thresholds[hold] = po, get_thresholds(y[fit], pi)
        seen[hold] += 1
        details.append(dict(fold=k, fit_n=len(fit), hold_n=len(hold), settings=settings))
    if not np.all(seen == 1) or not np.isfinite(p).all():
        raise ValueError('Incomplete or repeated OOF predictions')
    return dict(fixed=metrics(y, p), tuned=metrics(y, p, thresholds),
                all_positive=metrics(y, np.ones_like(p)), folds=details)


def freeze(ctx, x):
    y, g = ctx['y'], ctx['groups']
    splits = list(GroupKFold(4).split(y, y, g))
    blocks, inner, reference = {}, {}, {}
    ix = np.arange(len(y))
    for k in KEYS:
        c, p, _ = choose(ctx, x[k], splits)
        blocks[k] = fit_block(x[k], y, c)
        inner[k] = p
        reference[k] = predict_split(x[k], y, ix, ix, c)
    lock = dict(labels=list(LABELS), feature_order=list(KEYS), fusion_weights=W.tolist(),
                thresholds=get_thresholds(y, fuse(inner)).tolist(), blocks=blocks)
    np.testing.assert_allclose(predict_locked(x, lock), fuse(reference), rtol=1e-5, atol=1e-6)
    return lock


def learning_curve(ctx, x, seeds=(6201, 6202, 6203, 6204, 6205)):
    """Same held groups across nested subset sizes; full-size fits reused."""
    y, g = ctx['y'], ctx['groups']
    folds = outer_folds(ctx)
    sizes = (4, 8, 12, 16)
    if any(len(set(g[fit])) != 16 for fit, _ in folds):
        raise ValueError('Historical curve expects 20 TRAIN groups and 16 fit groups per fold')
    results = []
    full = evaluate_oof(ctx, x, folds)
    for size in sizes:
        values = []
        for seed in seeds if size < 16 else seeds[:1]:
            subset_folds = []
            for k, (fit, hold) in enumerate(folds, 1):
                groups = np.unique(g[fit])
                rng = np.random.default_rng(np.random.SeedSequence([seed, k]))
                for _ in range(1000):
                    order = rng.permutation(groups)
                    small = fit[np.isin(g[fit], order[:4])]
                    pos = y[small].sum(0)
                    if np.all((pos > 0) & (pos < len(small))):
                        break
                else:
                    raise ValueError('No 4-group subset with all-label support')
                subset_folds.append((np.sort(fit[np.isin(g[fit], order[:size])]), hold))
            result = full if size == 16 else evaluate_oof(ctx, x, subset_folds)
            values.append(result['tuned']['mAP'])
        results.append(dict(participants=size, mAP_mean=float(np.mean(values)),
                            mAP_sd=float(np.std(values)), distinct_repeats=len(values)))
    return results
