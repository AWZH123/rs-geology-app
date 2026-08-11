# -*- coding: utf-8 -*-
"""
KMeans 空间交叉验证核心测试（headless，OPENBLAS 线程限制以免 OOM）。

覆盖：空间/随机 CV 评分长度与有限性、泄漏比、coords/clusters 形状、
plot_spatial_cv 出图、缺坐标列报错。
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('VECLIB_MAXIMUM_THREADS', '1')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')

from rs_geology.core.ml.cv import run_spatial_cv, plot_spatial_cv


def _make_df(n=120, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        'f0': rng.random(n), 'f1': rng.random(n),
        'f2': rng.random(n), 'f3': rng.random(n),
        'x': rng.random(n) * 10, 'y': rng.random(n) * 10,
        'label': (rng.random(n) > 0.5).astype(int),
    })


def test_spatial_and_random_scores():
    df = _make_df()
    res = run_spatial_cv(df, ['f0', 'f1', 'f2', 'f3'], 'label',
                         model_key='random_forest', coords_cols=['x', 'y'],
                         cv=4, scoring='roc_auc')
    assert 'spatial' in res and 'random' in res
    assert len(res['spatial']['scores']) == 4
    assert len(res['random']['scores']) == 4
    assert np.isfinite(res['spatial']['mean'])
    assert np.isfinite(res['random']['mean'])
    assert res['spatial']['std'] >= 0
    assert np.isfinite(res['leakage_ratio']) and res['leakage_ratio'] > 0
    assert res['coords'].shape == (120, 2)
    assert res['clusters'].shape == (120,)


def test_plot_spatial_cv_figure():
    df = _make_df()
    res = run_spatial_cv(df, ['f0', 'f1', 'f2', 'f3'], 'label',
                         coords_cols=['x', 'y'], cv=4)
    fig = plot_spatial_cv(res)
    assert fig is not None
    import matplotlib.pyplot as plt
    plt.close(fig)


def test_missing_coords_raises():
    df = _make_df()
    try:
        run_spatial_cv(df, ['f0', 'f1', 'f2', 'f3'], 'label', coords_cols=None)
        assert False, "缺坐标列应抛 ValueError"
    except ValueError:
        pass
