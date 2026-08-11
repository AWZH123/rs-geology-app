# -*- coding: utf-8 -*-
"""阶段 2 不确定性量化核心测试（不依赖 GUI）。"""

import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from rs_geology.core.ml.uncertainty import (
    ensemble_uncertainty_map,
    quantile_uncertainty_map,
    bayesian_prospectivity_map,
)


def _rf():
    rng = np.random.default_rng(0)
    X = rng.random((200, 4))
    y = (X[:, 0] + X[:, 1] > 1.0).astype(int)
    rf = RandomForestClassifier(n_estimators=20, random_state=0)
    rf.fit(X, y)
    return rf


def test_ensemble_variance():
    rf = _rf()
    stack = np.random.default_rng(1).random((50, 50, 4))
    res = ensemble_uncertainty_map(rf, stack)
    assert res['mean'].shape == (50, 50)
    assert res['uncertainty'].shape == (50, 50)
    # 多树应有非零方差
    assert np.nanmax(res['uncertainty']) > 0
    assert res['method'] == 'ensemble_variance'


def test_quantile():
    rf = _rf()
    stack = np.random.default_rng(2).random((40, 40, 4))
    res = quantile_uncertainty_map(rf, stack, q_low=0.1, q_high=0.9)
    assert res['mean'].shape == (40, 40)
    assert res['uncertainty'].shape == (40, 40)
    assert np.all(res['upper'] >= res['lower'] - 1e-9)
    assert res['method'] == 'quantile'


def test_quantile_bad_q():
    rf = _rf()
    stack = np.random.default_rng(2).random((10, 10, 4))
    with pytest.raises(ValueError):
        quantile_uncertainty_map(rf, stack, q_low=0.9, q_high=0.1)


def test_ensemble_rejects_non_rf():
    lr = LogisticRegression()
    lr.fit(np.random.default_rng(3).random((60, 3)), np.array([0, 1] * 30))
    stack = np.random.default_rng(4).random((10, 10, 3))
    with pytest.raises(ValueError):
        ensemble_uncertainty_map(lr, stack)


def test_bayesian():
    X = np.random.default_rng(5).random((150, 4))
    y = np.array([0, 1] * 75)
    stack = np.random.default_rng(6).random((30, 30, 4))
    res = bayesian_prospectivity_map(X, y, stack)
    assert res['mean'].shape == (30, 30)
    assert res['uncertainty'].shape == (30, 30)
    assert np.nanmax(res['uncertainty']) >= 0
    assert res['method'] == 'gaussian_process'
