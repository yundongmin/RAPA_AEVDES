import csv
import numpy as np
import pytest
from aevdes.model import W, KEYS, DIMS, fuse, fit_block, predict_block, predict_split
from aevdes.data import read_manifest
from aevdes.features import geometry, starts_for_duration


def test_fusion():
    p = {k: np.full((2,3), i/10) for i,k in enumerate(KEYS,1)}
    np.testing.assert_allclose(fuse(p), [[.2,.25,.2]]*2)
    np.testing.assert_allclose(W.sum(1), 1)


def test_serialized_block():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(40,6)).astype(np.float32)
    x[0,0] = np.nan
    y = rng.integers(0,2,size=(40,3)); fit, hold = np.arange(30), np.arange(30,40)
    block = fit_block(x[fit], y[fit], 1.)
    np.testing.assert_allclose(predict_block(x[hold], block), predict_split(x,y,fit,hold,1.), atol=1e-6)


def test_participant_overlap(tmp_path):
    p = tmp_path/'m.csv'
    p.write_text('sample_id,participant,split,label_03,label_04,label_05\na,p,TRAIN,1,0,0\nb,p,TEST,0,1,0\n')
    with pytest.raises(ValueError, match='multiple partitions'):
        read_manifest(p)


def test_geometry_and_windows():
    face = [0,0,100,100,20,30,80,30,50,50,30,75,70,75,.99]
    x = geometry(face)
    assert x.shape == (10,) and np.isfinite(x).all()
    assert starts_for_duration(3.6) == [0.]
    assert starts_for_duration(7.6) == [0.,2.,4.]
