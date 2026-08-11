# -*- coding: utf-8 -*-
"""
已知矿点验证（阶段 1 预测评价）。

给定一张成矿有利度图（概率或任意评分）和已知矿点位置（二值掩膜），
计算：
  - ROC 曲线与 AUC（以全图像元为样本，矿点为正类）
  - 成功率/预测率曲线（success-rate / prediction-rate）：
      横轴 = 累计研究区面积比例，纵轴 = 累计已知矿点比例
      AUC 越高说明预测图越能把已知矿点集中在高有利度区
"""
from typing import Dict, Optional, Tuple

import numpy as np
import logging

try:
    from sklearn.metrics import roc_curve, auc as _sk_auc
    _HAS_SK = True
except ImportError:  # pragma: no cover
    _HAS_SK = False

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

logger = logging.getLogger('rs_geology')


def _trapz(y, x):
    """梯形积分兼容层：numpy>=2.0 用 trapezoid，旧版用 trapz。"""
    if hasattr(np, 'trapezoid'):
        return np.trapezoid(y, x)
    return np.trapz(y, x)


def roc_from_map(prob_map: np.ndarray, deposit_mask: np.ndarray,
                nodata_mask: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    以有利度图作为连续评分，矿点为阳性，计算 ROC 与 AUC。

    Returns: (fpr, tpr, auc)
    """
    pm = np.asarray(prob_map, dtype=np.float64)
    dm = np.asarray(deposit_mask, dtype=np.uint8)
    valid = np.isfinite(pm)
    if nodata_mask is not None:
        valid &= ~np.asarray(nodata_mask, dtype=bool)

    scores = pm[valid].ravel()
    labels = (dm[valid] > 0).ravel().astype(int)
    n_pos = int(labels.sum())
    if n_pos == 0:
        raise ValueError("矿点掩膜中没有阳性像元，无法计算 ROC")
    if n_pos == len(labels):
        raise ValueError("所有像元都是矿点，无法计算 ROC")

    if _HAS_SK:
        fpr, tpr, _ = roc_curve(labels, scores)
        a = float(_sk_auc(fpr, tpr))
    else:
        # 退化实现：按阈值排序
        order = np.argsort(-scores)
        labels_sorted = labels[order]
        tpr = np.concatenate([[0.0], np.cumsum(labels_sorted) / n_pos])
        fpr = np.concatenate([[0.0], np.cumsum(1 - labels_sorted) / (len(labels) - n_pos)])
        a = float(_trapz(tpr, fpr))
    return fpr, tpr, a


def success_rate_curve(prob_map: np.ndarray, deposit_mask: np.ndarray,
                       nodata_mask: Optional[np.ndarray] = None,
                       n_bins: int = 100) -> Dict:
    """
    成功率（预测率）曲线：按有利度从高到低分箱，累计面积比例 vs 累计矿点比例。

    Returns: {'area_frac': (n_bins+1,), 'deposit_frac': (n_bins+1,), 'auc': float}
    """
    pm = np.asarray(prob_map, dtype=np.float64)
    dm = np.asarray(deposit_mask, dtype=np.uint8)
    valid = np.isfinite(pm)
    if nodata_mask is not None:
        valid &= ~np.asarray(nodata_mask, dtype=bool)

    scores = pm[valid].ravel()
    labels = (dm[valid] > 0).ravel().astype(int)
    n_total = len(scores)
    n_pos = int(labels.sum())
    if n_pos == 0:
        raise ValueError("矿点掩膜中没有阳性像元，无法计算成功率曲线")

    order = np.argsort(-scores)  # 高有利度优先
    labels_sorted = labels[order]
    cum_dep = np.cumsum(labels_sorted)
    # 面积比例 = 排序后的像元序号 / 总像元
    area = np.arange(1, n_total + 1) / n_total
    dep = cum_dep / n_pos

    # 重采样到 n_bins 个点 + 起点 (0,0)
    if n_bins and n_bins < n_total:
        idx = np.linspace(0, n_total - 1, n_bins).astype(int)
        area = np.concatenate([[0.0], area[idx]])
        dep = np.concatenate([[0.0], dep[idx]])
    else:
        area = np.concatenate([[0.0], area])
        dep = np.concatenate([[0.0], dep])

    auc_val = float(_trapz(dep, area))  # 曲线下面积，理想=1
    return {'area_frac': area, 'deposit_frac': dep, 'auc': auc_val}


def validate_prospectivity(prob_map: np.ndarray, deposit_mask: np.ndarray,
                           nodata_mask: Optional[np.ndarray] = None,
                           n_bins: int = 100) -> Dict:
    """
    综合已知矿点验证：ROC/AUC + 成功率曲线，并返回关键统计量。

    额外返回：
      - pct_area_at_50 / pct_area_at_90：捕捉 50% / 90% 已知矿点所需的最小面积比例
      - random_auc：随机期望 AUC=0.5（对照）
    """
    fpr, tpr, roc_auc = roc_from_map(prob_map, deposit_mask, nodata_mask)
    sr = success_rate_curve(prob_map, deposit_mask, nodata_mask, n_bins)

    def _area_for_frac(dep_frac, target):
        idx = np.argmax(dep_frac >= target)
        return float(dep_frac[idx]) if dep_frac[idx] >= target else float(dep_frac[-1])

    # 捕捉 x% 矿点所需面积比例
    area_at_50 = float(np.interp(0.5, sr['deposit_frac'], sr['area_frac']))
    area_at_90 = float(np.interp(0.9, sr['deposit_frac'], sr['area_frac']))

    return {
        'roc_curve': (fpr, tpr),
        'roc_auc': roc_auc,
        'success_rate': sr,
        'success_rate_auc': sr['auc'],
        'area_for_50pct_deposits': area_at_50,
        'area_for_90pct_deposits': area_at_90,
        'n_deposits': int((np.asarray(deposit_mask) > 0).sum()),
        'random_auc': 0.5,
    }


def plot_known_deposit_validation(result: Dict, title: str = "已知矿点验证") -> plt.Figure:
    """绘制 ROC 曲线 + 成功率曲线（2 子图）。"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    _set_chinese_font()

    fpr, tpr = result['roc_curve']
    ax1.plot(fpr, tpr, lw=2, label=f"AUC = {result['roc_auc']:.3f}")
    ax1.plot([0, 1], [0, 1], 'k--', lw=1)
    ax1.set_xlim(0, 1); ax1.set_ylim(0, 1.05)
    ax1.set_xlabel('False Positive Rate')
    ax1.set_ylabel('True Positive Rate')
    ax1.set_title('ROC 曲线')
    ax1.legend(loc='lower right'); ax1.grid(alpha=0.3)

    sr = result['success_rate']
    ax2.plot(sr['area_frac'], sr['deposit_frac'], lw=2,
             label=f"曲线下面积 = {sr['auc']:.3f}")
    ax2.plot([0, 1], [0, 1], 'k--', lw=1, label='随机')
    ax2.set_xlim(0, 1); ax2.set_ylim(0, 1.05)
    ax2.set_xlabel('累计研究区面积比例')
    ax2.set_ylabel('累计已知矿点比例')
    ax2.set_title('成功率 / 预测率曲线')
    ax2.legend(loc='lower right'); ax2.grid(alpha=0.3)

    fig.suptitle(f"{title}（已知矿点 {result['n_deposits']} 个）")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    return fig


def _set_chinese_font():
    import platform
    system = platform.system()
    if system == 'Darwin':
        plt.rcParams['font.sans-serif'] = ['PingFang SC', 'Arial Unicode MS', 'Heiti TC']
    elif system == 'Windows':
        plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
    else:
        plt.rcParams['font.sans-serif'] = ['WenQuanYi Micro Hei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
