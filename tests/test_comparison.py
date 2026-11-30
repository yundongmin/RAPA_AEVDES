import numpy as np
from aevdes.model import KEYS, DIMS, W
from aevdes.comparison import compare_models, RECIPES
from aevdes.experiment import evaluate_oof


def test_comparison_matches_fixed_pipeline():
    rng = np.random.default_rng(19)
    groups = np.repeat(np.arange(10), 4)
    y = np.tile([[1,0,1],[0,1,0],[1,1,0],[0,0,1]], (10,1))
    x = {key: rng.normal(size=(len(y), dim)).astype(np.float64) for key, dim in zip(KEYS,DIMS)}
    ctx = {'y': y, 'groups': groups}
    result = compare_models(ctx, x)
    reference = evaluate_oof(ctx,x)
    for metric in ('mAP','macro_f1'):
        np.testing.assert_allclose(result['candidates']['classwise_av']['tuned'][metric], reference['tuned'][metric], atol=1e-12)
    assert result['candidates']['all_positive']['fixed'] == reference['all_positive']
    assert len(result['folds']) == 5
    for weights in RECIPES.values():
        np.testing.assert_allclose(weights.sum(1),1)
    np.testing.assert_array_equal(RECIPES['classwise_av'], W)
