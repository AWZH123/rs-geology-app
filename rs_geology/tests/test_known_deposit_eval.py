# -*- coding: utf-8 -*-
"""
已知矿点验证测试（阶段 1 预测评价）：ROC/AUC + 成功率/预测率曲线。

核心预期：与已知矿点空间相关的有利度图，其 AUC 应显著高于随机（0.5）。
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from rs_geology.core.ml.known_deposit_eval import (
    roc_from_map,
    success_rate_curve,
    validate_prospectivity,
    plot_known_deposit_validation,
)


def _deposit_and_maps(n=40, seed=0):
    """造一份矿点掩膜 + 高相关 / 随机 / 完美 三张有利度图。"""
    rng = np.random.default_rng(seed)
    deposit = np.zeros((n, n), dtype=np.uint8)
    deposit[: n // 3, :] = 1  # 顶部 1/3 为矿点区，保证正负两类都存在
    correlated = (deposit.astype(float) * 0.9
                  + rng.random((n, n)) * 0.1)
    random_map = rng.random((n, n))
    perfect = deposit.astype(float)
    return deposit, correlated, random_map, perfect


def test_roc_from_map_correlated_high_auc():
    deposit, correlated, _, _ = _deposit_and_maps()
    fpr, tpr, auc = roc_from_map(correlated, deposit)
    assert fpr.ndim == 1 and tpr.ndim == 1
    assert auc > 0.85


def test_roc_from_map_random_near_05():
    deposit, _, random_map, _ = _deposit_and_maps()
    _, _, auc = roc_from_map(random_map, deposit)
    assert 0.3 < auc < 0.7


def test_roc_from_map_perfect():
    deposit, _, _, perfect = _deposit_and_maps()
    _, _, auc = roc_from_map(perfect, deposit)
    assert auc > 0.99


def test_roc_from_map_nodata_mask():
    deposit, correlated, _, _ = _deposit_and_maps()
    nodata = np.zeros_like(deposit, dtype=bool)
    nodata[0, 0] = True  # 屏蔽一个像元
    fpr, tpr, auc = roc_from_map(correlated, deposit, nodata_mask=nodata)
    assert auc > 0.85


def test_roc_from_map_no_positive_raises():
    deposit = np.zeros((10, 10), dtype=np.uint8)
    score = np.random.default_rng(0).random((10, 10))
    try:
        roc_from_map(score, deposit)
        assert False, "应当因无阳性矿点而抛错"
    except ValueError:
        pass


def test_success_rate_curve_correlated():
    deposit, correlated, _, _ = _deposit_and_maps()
    sr = success_rate_curve(correlated, deposit)
    # 成功率曲线 AUC 显著高于随机(0.5)；注意：成功率 AUC 上限受矿点密度约束
    # （矿点占 1/3 面积时理论最大 AUC≈0.833），此处只需明显优于随机即可
    assert sr['auc'] > 0.70
    assert len(sr['area_frac']) == len(sr['deposit_frac'])
    # 单调递增
    assert np.all(np.diff(sr['area_frac']) >= 0)
    assert np.all(np.diff(sr['deposit_frac']) >= 0)
    assert sr['area_frac'][0] == 0.0 and sr['deposit_frac'][0] == 0.0


def test_validate_prospectivity_keys_and_ordering():
    deposit, correlated, _, _ = _deposit_and_maps()
    res = validate_prospectivity(correlated, deposit)
    for key in ('roc_curve', 'roc_auc', 'success_rate', 'success_rate_auc',
                'area_for_50pct_deposits', 'area_for_90pct_deposits',
                'n_deposits', 'random_auc'):
        assert key in res
    assert res['roc_auc'] > 0.85
    assert res['random_auc'] == 0.5
    assert res['n_deposits'] == int(deposit.sum())
    # 捕捉 90% 矿点所需面积 >= 捕捉 50% 矿点所需面积
    assert res['area_for_90pct_deposits'] >= res['area_for_50pct_deposits']
    assert 0.0 <= res['area_for_50pct_deposits'] <= 1.0


def test_validate_prospectivity_n_bins():
    deposit, correlated, _, _ = _deposit_and_maps()
    res = validate_prospectivity(correlated, deposit, n_bins=20)
    sr = res['success_rate']
    assert len(sr['area_frac']) == 21  # 20 个重采样点 + 起点 (0,0)


def test_plot_known_deposit_validation():
    deposit, correlated, _, _ = _deposit_and_maps()
    res = validate_prospectivity(correlated, deposit)
    fig = plot_known_deposit_validation(res, title="测试")
    assert isinstance(fig, matplotlib.figure.Figure)
    assert len(fig.axes) == 2
    plt.close(fig)
