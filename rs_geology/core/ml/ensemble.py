# -*- coding: utf-8 -*-
"""
阶段 2 深化：多模型集成 / 后验概率校准 / 敏感性分析
===================================================
三项面向「论文创新点」的可靠性分析：

1. 多模型集成（ensemble）：用多个基学习器（RF / GBM / 逻辑回归等）的概率图
   做软投票（平均），并输出「集成分歧图」（各模型概率标准差），分歧大处即
   模型不确定/证据不足区，可与阶段2的不确定性量化互补。

2. 后验概率校准（calibration）：成矿有利度常是未校准的相对得分，直接用其当
   "矿化概率" 会过/欠自信。用 CalibratedClassifierCV（sigmoid / isotonic）做
   概率校准，并对比校准前后校准曲线与 Brier 分数。

3. 敏感性分析（sensitivity）：基于置换重要性，量化每个特征对模型判别（AUC）
   的贡献，识别主控矿致要素，支撑「三位一体」预测要素取舍。

纯函数，不依赖 GUI；图件由调用方以 Figure / base64 使用。
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from typing import Dict, List, Optional

from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import brier_score_loss
from sklearn.inspection import permutation_importance


def ensemble_proba(models: List, feature_stack: np.ndarray,
                   scaler=None, vote: str = 'soft') -> Dict:
    """
    对多个已训练模型做概率集成。

    参数:
        models: 已训练估计器列表（需支持 predict_proba）
        feature_stack: (H, W, n) 或 (N, n) 特征栈
        scaler: 可选缩放器（对所有模型统一作用一次）
        vote: 'soft'（平均概率，默认）/ 'mean'（同 soft）

    返回:
        {'mean': (H,W) 或 (N,) 集成概率, 'std': 集成分歧,
         'per_model': [各模型概率图], 'vote': 'soft', 'n_models': int}
    """
    if feature_stack.ndim == 3:
        h, w, n = feature_stack.shape
        flat = feature_stack.reshape(-1, n)
    else:
        flat = feature_stack
        h = w = None

    if scaler is not None:
        flat = scaler.transform(flat)

    probas = []
    for m in models:
        p = m.predict_proba(flat)[:, 1]
        probas.append(p)
    probas = np.asarray(probas)  # (n_models, N)

    mean = probas.mean(axis=0)
    std = probas.std(axis=0)

    if h is not None:
        mean = mean.reshape(h, w)
        std = std.reshape(h, w)

    return {
        'mean': mean,
        'std': std,
        'per_model': [p.reshape(h, w) if h is not None else p for p in probas],
        'vote': vote,
        'n_models': len(models),
    }


def calibrate_classifier(model, X: np.ndarray, y: np.ndarray,
                         method: str = 'isotonic', cv: int = 5) -> Dict:
    """
    对已有分类器做概率校准，并返回校准前后对比。

    返回:
        {
          'calibrated_model': CalibratedClassifierCV,
          'raw_probs': 原始模型（交叉验证 Out-of-Fold）概率,
          'cal_probs': 校准后概率,
          'curve_raw': (frac_pos, mean_pred) 原始,
          'curve_cal': (frac_pos, mean_pred) 校准后,
          'brier_raw': float, 'brier_cal': float,
          'method': method, 'cv': cv
        }
    """
    from sklearn.model_selection import cross_val_predict

    raw_probs = cross_val_predict(model, X, y, cv=cv, method='predict_proba', n_jobs=1)[:, 1]
    calibrated = CalibratedClassifierCV(model, method=method, cv=cv)
    calibrated.fit(X, y)
    cal_probs = calibrated.predict_proba(X)[:, 1]

    n_bins = 10
    true_r, pred_r = calibration_curve(y, raw_probs, n_bins=n_bins, strategy='uniform')
    true_c, pred_c = calibration_curve(y, cal_probs, n_bins=n_bins, strategy='uniform')

    return {
        'calibrated_model': calibrated,
        'raw_probs': raw_probs,
        'cal_probs': cal_probs,
        'curve_raw': (true_r, pred_r),
        'curve_cal': (true_c, pred_c),
        'brier_raw': float(brier_score_loss(y, raw_probs)),
        'brier_cal': float(brier_score_loss(y, cal_probs)),
        'method': method,
        'cv': cv,
    }


def permutation_sensitivity(model, X: np.ndarray, y: np.ndarray,
                            feature_cols: List[str],
                            scoring: str = 'roc_auc',
                            n_repeats: int = 10,
                            random_state: int = 42) -> Dict:
    """
    基于置换重要性的特征敏感性分析（量化各特征对模型判别 AUC 的贡献）。

    返回:
        {'sensitivity': {特征: 平均重要性(降序)}, 'n_features': int,
         'scoring': scoring}
    """
    pi = permutation_importance(model, X, y, scoring=scoring,
                                 n_repeats=n_repeats, random_state=random_state, n_jobs=1)
    sens = {c: float(v) for c, v in zip(feature_cols, pi.importances_mean)}
    sens = dict(sorted(sens.items(), key=lambda kv: kv[1], reverse=True))
    return {'sensitivity': sens, 'n_features': len(feature_cols), 'scoring': scoring}


def plot_calibration(result: Dict, title: str = '概率校准曲线') -> plt.Figure:
    """绘制校准前后校准曲线 + 完美校准对角线。"""
    from .evaluation import _set_chinese_font
    _set_chinese_font()
    true_r, pred_r = result['curve_raw']
    true_c, pred_c = result['curve_cal']
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(pred_r, true_r, 'o-', color='#c0392b',
            label=f"原始 (Brier={result['brier_raw']:.3f})")
    ax.plot(pred_c, true_c, 's-', color='#2980b9',
            label=f"校准后 {result['method']} (Brier={result['brier_cal']:.3f})")
    ax.plot([0, 1], [0, 1], 'k--', label='完美校准')
    ax.set_xlabel('预测概率')
    ax.set_ylabel('实际正类频率')
    ax.set_title(title)
    ax.legend(loc='upper left')
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def plot_sensitivity(sens: Dict, title: str = '特征敏感性（置换重要性）') -> plt.Figure:
    """绘制特征敏感性水平柱状图。"""
    from .evaluation import _set_chinese_font
    _set_chinese_font()
    d = sens['sensitivity']
    names = list(d.keys())[::-1]
    vals = [d[n] for n in names]
    fig, ax = plt.subplots(figsize=(7, max(3, 0.4 * len(names))))
    ax.barh(names, vals, color='seagreen')
    ax.set_xlabel('敏感性（AUC 下降量）')
    ax.set_title(title)
    ax.grid(True, axis='x', alpha=0.3)
    fig.tight_layout()
    return fig
