# -*- coding: utf-8 -*-
"""
独立时空验证（让 ROC-AUC 结论更可信）
====================================
已知矿点验证给出点估计 AUC，但科研论文需要更严谨：
  - bootstrap_auc：对 AUC 给 95% 置信区间（避免单点估计误导）；
  - spatial_block_auc：把研究区按空间分块，逐块独立算 AUC（模型在「从未见过」的
    空间单元上的泛化）——比点/随机 CV 更接近真实外推能力；
  - omission_analysis：不同阈值下的矿点捕获率与漏报数（已知矿点漏报分析）。
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.cluster import KMeans


def bootstrap_auc(y_true, y_score, n_boot: int = 1000, seed: int = 0) -> Dict:
    """返回 AUC 及其 95% bootstrap 置信区间。"""
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    n = len(y_true)
    if n == 0 or len(np.unique(y_true)) < 2:
        return {'auc': float('nan'), 'ci_low': float('nan'),
                'ci_high': float('nan'), 'n': n}
    rng = np.random.default_rng(seed)
    aucs = []
    for _ in range(n_boot):
        s = rng.integers(0, n, n)
        if len(np.unique(y_true[s])) < 2:
            continue
        aucs.append(roc_auc_score(y_true[s], y_score[s]))
    aucs = np.asarray(aucs)
    return {
        'auc': float(roc_auc_score(y_true, y_score)),
        'ci_low': float(np.percentile(aucs, 2.5)),
        'ci_high': float(np.percentile(aucs, 97.5)),
        'n': n,
    }


def spatial_block_auc(prob_map: np.ndarray,
                      deposit_mask: np.ndarray,
                      grid=None,
                      n_blocks: int = 5,
                      seed: int = 0) -> Dict:
    """按空间分块（KMeans 对像元坐标聚类）逐块独立计算 AUC。"""
    prob = np.asarray(prob_map, dtype=float)
    mask = np.asarray(deposit_mask, bool)
    valid = ~np.isnan(prob)
    rows, cols = np.where(valid)
    if len(rows) == 0:
        return {'per_block': [], 'mean': float('nan'), 'std': float('nan'), 'n_blocks': 0}
    pts = np.stack([rows, cols], axis=1).astype(float)
    km = KMeans(n_clusters=n_blocks, n_init=5, random_state=seed)
    labels = km.fit_predict(pts)
    per = []
    for b in range(n_blocks):
        sel = labels == b
        yt = mask[rows[sel], cols[sel]].astype(int)
        ys = prob[rows[sel], cols[sel]]
        if len(np.unique(yt)) < 2:
            continue
        per.append(float(roc_auc_score(yt, ys)))
    per = np.asarray(per)
    if len(per) == 0:
        return {'per_block': [], 'mean': float('nan'), 'std': float('nan'), 'n_blocks': 0}
    return {'per_block': per.tolist(), 'mean': float(per.mean()),
            'std': float(per.std()), 'n_blocks': len(per)}


def omission_analysis(prob_map: np.ndarray,
                      deposit_mask: np.ndarray,
                      thresholds: Tuple[float, ...] = (0.5, 0.6, 0.7, 0.8)
                      ) -> List[Dict]:
    """不同阈值下的矿点捕获率与漏报数。"""
    prob = np.asarray(prob_map, dtype=float)
    mask = np.asarray(deposit_mask, bool)
    total = int(mask.sum())
    out = []
    for t in thresholds:
        captured = int((prob[mask] >= t).sum()) if total else 0
        out.append({
            'threshold': float(t),
            'captured': captured,
            'total': total,
            'omitted': total - captured,
            'capture_rate': (captured / total) if total else float('nan'),
        })
    return out


def plot_independent_validation(result: Dict,
                                title: str = '独立时空验证') -> 'plt.Figure':
    """左：空间分块 AUC 柱状图；右：不同阈值矿点捕获率（漏报分析）。"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from .evaluation import _set_chinese_font
    _set_chinese_font()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    sb = result.get('spatial_block', {})
    pb = sb.get('per_block', [])
    if pb:
        ax1.bar(range(1, len(pb) + 1), pb)
        m, s = sb.get('mean', float('nan')), sb.get('std', float('nan'))
        ax1.axhline(m, color='r', ls='--', label=f'均值 {m:.3f}±{s:.3f}')
        ax1.set_xlabel('空间块')
        ax1.set_ylabel('AUC')
        ax1.legend()
    ax1.set_title('空间分块 AUC')

    om = result.get('omission', [])
    if om:
        ts = [o['threshold'] for o in om]
        cr = [o['capture_rate'] for o in om]
        ax2.plot(ts, cr, 'o-', color='steelblue')
        ax2.set_xlabel('概率阈值')
        ax2.set_ylabel('矿点捕获率')
        ax2.set_title('漏报分析')
        ax2.grid(True, alpha=0.3)
    fig.suptitle(title)
    fig.tight_layout()
    return fig
