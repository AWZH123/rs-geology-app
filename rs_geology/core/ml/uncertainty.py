# -*- coding: utf-8 -*-
"""
阶段 2 · 不确定性量化
====================
矿点稀少时，成矿有利度图应带置信度。提供三种方法：

  - 集成方差（ensemble_variance）：随机森林各树预测概率的方差
  - 分位数（quantile）：随机森林各树预测概率的分位数区间宽度
  - 贝叶斯（gaussian_process）：GaussianProcessRegressor 拟合 0/1 标签的均值 + 标准差

统一返回 dict：{'mean', 'uncertainty', ...}，便于 GUI 加「有利度」与「不确定性」两层。
集成类方法仅支持含 estimators_ 的随机森林类模型；XGBoost 等单模型请改用贝叶斯方法。
"""

import numpy as np
import logging
from typing import Dict, Optional, Tuple

logger = logging.getLogger('rs_geology')


def _to_flat(feature_stack):
    arr = np.asarray(feature_stack, dtype=np.float64)
    if arr.ndim == 3:
        h, w, c = arr.shape
        return arr.reshape(-1, c), (h, w)
    return arr, None


def _back(flat_arr, shape):
    if shape is None:
        return flat_arr
    return flat_arr.reshape(shape)


def _collect_tree_preds(model, flat: np.ndarray, scaler):
    """收集随机森林各树对有效像元的正类预测概率。"""
    estimators = getattr(model, 'estimators_', None)
    if estimators is None:
        raise ValueError('模型无 estimators_ 属性，集成方法仅支持随机森林类模型（RF/XGBoost 等单模型不支持）')
    valid = np.all(np.isfinite(flat), axis=1)
    preds = np.full((len(estimators), flat.shape[0]), np.nan, dtype=np.float64)
    if valid.any():
        x = flat[valid]
        if scaler is not None:
            x = scaler.transform(x)
        for i, est in enumerate(estimators):
            preds[i, valid] = est.predict_proba(x)[:, 1]
    return preds, valid


def ensemble_uncertainty_map(model, feature_stack, scaler=None) -> Dict:
    """
    集成方差：随机森林各树预测概率的均值（有利度）与标准差（不确定性）。

    返回 {'mean', 'std', 'uncertainty', 'method'}。
    """
    flat, shape = _to_flat(feature_stack)
    preds, valid = _collect_tree_preds(model, flat, scaler)
    mean = np.full(flat.shape[0], np.nan)
    std = np.full(flat.shape[0], np.nan)
    if valid.any():
        mean[valid] = np.nanmean(preds[:, valid], axis=0)
        std[valid] = np.nanstd(preds[:, valid], axis=0)
    return {
        'mean': _back(mean, shape),
        'std': _back(std, shape),
        'uncertainty': _back(std, shape),
        'method': 'ensemble_variance',
    }


def quantile_uncertainty_map(model, feature_stack, scaler=None,
                             q_low: float = 0.1, q_high: float = 0.9) -> Dict:
    """
    分位数区间：随机森林各树预测概率的 (q_low, 0.5, q_high) 分位与区间宽度作为不确定性。

    返回 {'mean'(=中位), 'lower', 'median', 'upper', 'uncertainty', 'method'}。
    """
    if not (0.0 < q_low < q_high < 1.0):
        raise ValueError('需满足 0 < q_low < q_high < 1')
    flat, shape = _to_flat(feature_stack)
    preds, valid = _collect_tree_preds(model, flat, scaler)
    median = np.full(flat.shape[0], np.nan)
    lower = np.full(flat.shape[0], np.nan)
    upper = np.full(flat.shape[0], np.nan)
    if valid.any():
        pv = preds[:, valid]
        median[valid] = np.quantile(pv, 0.5, axis=0)
        lower[valid] = np.quantile(pv, q_low, axis=0)
        upper[valid] = np.quantile(pv, q_high, axis=0)
    return {
        'mean': _back(median, shape),
        'median': _back(median, shape),
        'lower': _back(lower, shape),
        'upper': _back(upper, shape),
        'uncertainty': _back(upper - lower, shape),
        'method': 'quantile',
    }


def bayesian_prospectivity_map(X_train, y_train, feature_stack, scaler=None,
                               alpha: float = 1.0) -> Dict:
    """
    贝叶斯（高斯过程回归拟合 0/1 标签）：
      mean = 概率化后的预测均值，uncertainty = 预测标准差。
    适用于中小样本；大数据会因 O(n^3) 变慢，调用方应控制训练样本量。

    返回 {'mean', 'std', 'uncertainty', 'method'}。
    """
    try:
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import RBF, ConstantKernel
    except ImportError:
        raise ImportError('贝叶斯方法需要 scikit-learn')

    Xtr = np.asarray(X_train, dtype=np.float64)
    ytr = np.asarray(y_train, dtype=np.float64)
    if scaler is not None:
        Xtr = scaler.transform(Xtr)
    n_feat = Xtr.shape[1]
    kernel = ConstantKernel(1.0) * RBF(length_scale=np.ones(n_feat))
    gp = GaussianProcessRegressor(kernel=kernel, alpha=alpha, normalize_y=True,
                                  n_restarts_optimizer=0)
    gp.fit(Xtr, ytr)

    flat, shape = _to_flat(feature_stack)
    mean = np.full(flat.shape[0], np.nan)
    std = np.full(flat.shape[0], np.nan)
    valid = np.all(np.isfinite(flat), axis=1)
    if valid.any():
        x = flat[valid]
        if scaler is not None:
            x = scaler.transform(x)
        mu, sd = gp.predict(x, return_std=True)
        mean[valid] = np.clip(mu, 0.0, 1.0)
        std[valid] = sd
    return {
        'mean': _back(mean, shape),
        'std': _back(std, shape),
        'uncertainty': _back(std, shape),
        'method': 'gaussian_process',
    }
