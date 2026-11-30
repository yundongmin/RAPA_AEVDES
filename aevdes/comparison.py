"""Fixed-recipe comparisons using shared TRAIN-only inner/outer folds."""
import numpy as np
from sklearn.model_selection import GroupKFold
from .experiment import outer_folds
from .model import KEYS, W, component, metrics, get_thresholds


def uniform(weights):
    return np.tile(weights, (3, 1)).astype(float)


RECIPES = {
    'egemaps_audio': uniform([1, 0, 0, 0]),
    'adv_audio': uniform([0, 1, 0, 0]),
    'local_geometry_video': uniform([0, 0, 1, 0]),
    'local_mean_video': uniform([0, 0, 0, 1]),
    'egemaps_local_50_50': uniform([.5, 0, .5, 0]),
    'adv_local_mean_75_25': uniform([0, .75, 0, .25]),
    'classwise_av': W.copy(),
}


def mix(parts, index, weights):
    return np.einsum('nkj,jk->nj', np.stack([parts[k][index] for k in KEYS], axis=1), weights)


def compare_models(ctx, x):
    """Exploratory OOF comparison, not an independent estimate or exact historical rerun.

    Reuse component predictions across fixed recipes; select C and thresholds
    only from each outer fit partition's grouped inner predictions.
    """
    y, groups = ctx['y'], ctx['groups']
    results = {name: (np.full(y.shape, np.nan), np.full(y.shape, np.nan)) for name in RECIPES}
    seen = np.zeros(len(y), dtype=int)
    details = []
    for k, (fit, hold) in enumerate(outer_folds(ctx), 1):
        if set(groups[fit]) & set(groups[hold]):
            raise ValueError('Participant overlap')
        inner = list(GroupKFold(4).split(y[fit], y[fit], groups[fit]))
        parts = {key: component(ctx, x[key], fit, hold, inner) for key in KEYS}
        thresholds_by_recipe = {}
        for name, weights in RECIPES.items():
            p, t = results[name]
            p[hold] = mix(parts, 1, weights)
            threshold = get_thresholds(y[fit], mix(parts, 0, weights))
            t[hold] = threshold
            thresholds_by_recipe[name] = threshold.tolist()
        seen[hold] += 1
        details.append({'fold': k, 'fit_n': len(fit), 'hold_n': len(hold),
                        'components': {key: parts[key][2] for key in KEYS},
                        'thresholds': thresholds_by_recipe})
    if not np.all(seen == 1):
        raise ValueError('Incomplete or repeated OOF predictions')
    candidates = {}
    for name, (p, t) in results.items():
        if not np.isfinite(p).all() or not np.isfinite(t).all():
            raise ValueError('Incomplete predictions or thresholds')
        candidates[name] = dict(weights=RECIPES[name].tolist(), fixed=metrics(y, p), tuned=metrics(y, p, t))
    baseline = metrics(y, np.ones_like(y, dtype=float))
    candidates['all_positive'] = dict(fixed=baseline, tuned=baseline)
    return dict(scope='TRAIN pooled OOF; exploratory fixed recipes', candidates=candidates, folds=details)
