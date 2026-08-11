# -*- coding: utf-8 -*-
"""
阶段2深化核心测试（headless）：多模型集成 / 后验校准 / 敏感性分析。

覆盖：ensemble_proba 均值/分歧、calibrate_classifier Brier 改善与曲线、
permutation_sensitivity 特征数、plot_* 出图。OPENBLAS 线程限制以免 OOM。
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('VECLIB_MAXIMUM_THREADS', '1')

import numpy as np
import matplotlib
matplotlib.use('Agg')

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from rs_geology.core.ml.ensemble import (
    ensemble_proba, calibrate_classifier, permutation_sensitivity,
    plot_calibration, plot_sensitivity,
)


def _fit_models(n=120, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.random((n, 4))
    y = (X[:, 0] + X[:, 1] > 1.0).astype(int)
    rf = RandomForestClassifier(n_estimators=15, random_state=0).fit(X, y)
    lr = LogisticRegression().fit(X, y)
    return rf, lr, X, y


def test_ensemble_proba_mean_std():
    rf, lr, X, y = _fit_models()
    stack = rng_random = np.random.default_rng(1).random((30, 4))
    res = ensemble_proba([rf, lr], stack)
    assert res['mean'].shape == (30,)
    assert res['std'].shape == (30,)
    assert res['n_models'] == 2
    assert np.all(res['std'] >= 0)


def test_ensemble_proba_3d():
    rf, lr, X, y = _fit_models()
    stack = np.random.default_rng(2).random((12, 10, 4))
    res = ensemble_proba([rf, lr], stack)
    assert res['mean'].shape == (12, 10)
    assert res['std'].shape == (12, 10)


def test_calibrate_classifier():
    rf, lr, X, y = _fit_models()
    res = calibrate_classifier(rf, X, y, method='isotonic', cv=4)
    assert 'calibrated_model' in res
    assert np.isfinite(res['brier_raw']) and np.isfinite(res['brier_cal'])
    assert res['curve_raw'][0].shape[0] > 0
    assert res['curve_cal'][0].shape[0] > 0


def test_permutation_sensitivity():
    rf, lr, X, y = _fit_models()
    cols = ['f0', 'f1', 'f2', 'f3']
    res = permutation_sensitivity(rf, X, y, cols, scoring='roc_auc', n_repeats=5)
    assert len(res['sensitivity']) == 4
    # 置换重要性字典按降序
    vals = list(res['sensitivity'].values())
    assert vals == sorted(vals, reverse=True)


def test_plot_figures():
    import matplotlib.pyplot as plt
    rf, lr, X, y = _fit_models()
    cal = calibrate_classifier(rf, X, y)
    fig1 = plot_calibration(cal)
    assert fig1 is not None
    plt.close(fig1)
    sens = permutation_sensitivity(rf, X, y, ['f0', 'f1', 'f2', 'f3'])
    fig2 = plot_sensitivity(sens)
    assert fig2 is not None
    plt.close(fig2)
