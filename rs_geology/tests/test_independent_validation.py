# -*- coding: utf-8 -*-
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from rs_geology.core.ml.independent_validation import (
    bootstrap_auc, spatial_block_auc, omission_analysis, plot_independent_validation,
)


def _data():
    rng = np.random.default_rng(0)
    prob = rng.random((40, 40))
    mask = np.zeros((40, 40), bool)
    # 在左上半放高概率矿点，右下半放低概率（制造空间结构）
    for _ in range(8):
        r, c = rng.integers(0, 20), rng.integers(0, 20)
        mask[r, c] = True
        prob[r, c] = rng.uniform(0.7, 0.95)
    for _ in range(8):
        r, c = rng.integers(20, 40), rng.integers(20, 40)
        mask[r, c] = True
        prob[r, c] = rng.uniform(0.05, 0.3)
    return prob, mask


def test_bootstrap_ci_contains_auc():
    y = np.array([0, 0, 1, 1, 0, 1, 0, 1])
    s = np.array([0.1, 0.2, 0.8, 0.9, 0.3, 0.7, 0.4, 0.85])
    b = bootstrap_auc(y, s, n_boot=200)
    assert b['ci_low'] <= b['auc'] <= b['ci_high']
    assert b['n'] == 8


def test_spatial_block_auc():
    prob, mask = _data()
    res = spatial_block_auc(prob, mask, n_blocks=4, seed=1)
    assert res['n_blocks'] >= 1
    assert 0 <= res['mean'] <= 1
    assert len(res['per_block']) == res['n_blocks']


def test_omission_monotonic():
    prob, mask = _data()
    om = omission_analysis(prob, mask, thresholds=(0.5, 0.6, 0.7, 0.8))
    rates = [o['capture_rate'] for o in om]
    # 阈值越高，捕获率应不增
    assert all(rates[i] >= rates[i + 1] for i in range(len(rates) - 1))
    assert om[0]['total'] == int(mask.sum())


def test_plot_returns_figure():
    prob, mask = _data()
    res = {
        'overall_auc': 0.8,
        'bootstrap': {'ci_low': 0.7, 'ci_high': 0.9},
        'spatial_block': spatial_block_auc(prob, mask, n_blocks=4),
        'omission': omission_analysis(prob, mask),
    }
    fig = plot_independent_validation(res)
    import matplotlib.figure
    assert isinstance(fig, matplotlib.figure.Figure)
    plt.close(fig)
