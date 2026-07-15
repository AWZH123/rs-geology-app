# -*- coding: utf-8 -*-
"""
地球化学元素异常统计
- 异常下限计算（均值+2倍标准差、背景上限、分形法）
- 富集系数
- 元素相关矩阵与聚类
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Union


def _safe_numeric_series(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors='coerce').dropna()


def anomaly_threshold(values: np.ndarray,
                      method: str = 'mean_std',
                      n_std: float = 2.0,
                      percentile: float = 95.0) -> float:
    """
    计算元素异常下限。

    Args:
        method: 'mean_std', 'percentile', 'fractal'
        n_std: mean_std 方法的标准差倍数
        percentile: percentile 方法的百分位
    """
    valid = values[np.isfinite(values)]
    if valid.size == 0:
        return np.nan

    if method == 'mean_std':
        return float(valid.mean() + n_std * valid.std())
    elif method == 'percentile':
        return float(np.percentile(valid, percentile))
    elif method == 'fractal':
        return _fractal_threshold(valid)
    else:
        raise ValueError(f"不支持的阈值方法: {method}")


def _fractal_threshold(values: np.ndarray) -> float:
    """
    基于含量-面积分形模型（C-A）估算异常下限。
    简化实现：取双对数直方图拐点。
    """
    valid = np.sort(values[np.isfinite(values) & (values > 0)])
    if valid.size < 10:
        return float(np.percentile(valid, 95))
    log_vals = np.log10(valid)
    # 计算累积面积（反向排序后的序号）
    area = np.arange(1, len(valid) + 1)[::-1]
    log_area = np.log10(area)
    # 分段线性拟合，找最佳断点
    best_err = np.inf
    best_threshold = valid[-1]
    for i in range(5, len(valid) - 5):
        # 左侧拟合
        coef1 = np.polyfit(log_vals[:i], log_area[:i], 1)
        pred1 = np.polyval(coef1, log_vals[:i])
        # 右侧拟合
        coef2 = np.polyfit(log_vals[i:], log_area[i:], 1)
        pred2 = np.polyval(coef2, log_vals[i:])
        err = np.sum((log_area[:i] - pred1) ** 2) + np.sum((log_area[i:] - pred2) ** 2)
        if err < best_err:
            best_err = err
            best_threshold = valid[i]
    return float(best_threshold)


def element_anomaly_stats(df: pd.DataFrame,
                          element_cols: Union[str, List[str]],
                          method: str = 'mean_std',
                          n_std: float = 2.0) -> pd.DataFrame:
    """
    计算多个元素的异常统计。
    返回 DataFrame: count, mean, std, min, max, threshold, anomaly_count, anomaly_ratio
    """
    if isinstance(element_cols, str):
        element_cols = [element_cols]
    rows = []
    for col in element_cols:
        vals = _safe_numeric_series(df[col]).values
        if vals.size == 0:
            continue
        threshold = anomaly_threshold(vals, method=method, n_std=n_std)
        anomaly_mask = vals > threshold
        rows.append({
            'element': col,
            'count': len(vals),
            'mean': float(vals.mean()),
            'std': float(vals.std()),
            'min': float(vals.min()),
            'max': float(vals.max()),
            'threshold': threshold,
            'anomaly_count': int(anomaly_mask.sum()),
            'anomaly_ratio': float(anomaly_mask.mean()),
        })
    return pd.DataFrame(rows)


def enrichment_factor(df: pd.DataFrame,
                      element_cols: List[str],
                      reference: Optional[Dict[str, float]] = None,
                      normalize_col: Optional[str] = None) -> pd.DataFrame:
    """
    计算富集系数。
    reference: 背景值字典，未提供时用元素平均值。
    normalize_col: 可选的归一化元素（如 Al2O3）。
    """
    result = pd.DataFrame(index=df.index)
    for col in element_cols:
        vals = pd.to_numeric(df[col], errors='coerce')
        if vals.isna().all():
            continue
        ref = reference.get(col, vals.mean()) if reference else vals.mean()
        if normalize_col and normalize_col in df.columns:
            norm = pd.to_numeric(df[normalize_col], errors='coerce')
            ref_norm = reference.get(normalize_col, norm.mean()) if reference else norm.mean()
            result[f"EF_{col}"] = (vals / norm) / (ref / ref_norm)
        else:
            result[f"EF_{col}"] = vals / ref
    return result


def correlation_matrix(df: pd.DataFrame,
                       element_cols: List[str],
                       method: str = 'pearson') -> pd.DataFrame:
    """计算元素相关系数矩阵。"""
    sub = df[element_cols].apply(pd.to_numeric, errors='coerce')
    return sub.corr(method=method)


def hierarchical_cluster(df: pd.DataFrame,
                         element_cols: List[str],
                         n_clusters: int = 3) -> Dict:
    """
    对元素做层次聚类（基于相关系数距离）。
    返回 {'linkage': ..., 'labels': ..., 'order': ...}。
    """
    from scipy.cluster.hierarchy import linkage, dendrogram
    from scipy.spatial.distance import squareform

    corr = correlation_matrix(df, element_cols)
    # 距离 = 1 - |相关系数|
    dist = 1 - np.abs(corr.values)
    np.fill_diagonal(dist.values, 0)
    condensed = squareform(dist, checks=False)
    Z = linkage(condensed, method='average')
    # 使用 scipy dendrogram 获取排序
    dn = dendrogram(Z, labels=element_cols, no_plot=True)
    return {
        'linkage': Z,
        'labels': element_cols,
        'order': dn['leaves'],
    }


def dispersion_pattern(df: pd.DataFrame,
                       element_cols: List[str],
                       group_col: Optional[str] = None) -> pd.DataFrame:
    """
    计算元素分散/富集模式：均值 ± 标准差，可选按分组统计。
    """
    if group_col and group_col in df.columns:
        groups = df.groupby(group_col)
        rows = []
        for g_name, g_df in groups:
            for col in element_cols:
                vals = pd.to_numeric(g_df[col], errors='coerce').dropna()
                if vals.empty:
                    continue
                rows.append({
                    'group': g_name,
                    'element': col,
                    'mean': vals.mean(),
                    'std': vals.std(),
                    'cv': vals.std() / (vals.mean() + 1e-12),
                })
        return pd.DataFrame(rows)
    else:
        rows = []
        for col in element_cols:
            vals = pd.to_numeric(df[col], errors='coerce').dropna()
            if vals.empty:
                continue
            rows.append({
                'element': col,
                'mean': vals.mean(),
                'std': vals.std(),
                'cv': vals.std() / (vals.mean() + 1e-12),
            })
        return pd.DataFrame(rows)
