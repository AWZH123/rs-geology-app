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
                      percentile: float = 95.0,
                      n_breaks: int = 2,
                      contrast_k: float = 1.5) -> float:
    """
    计算元素异常下限（异常下限阈值）。

    Args:
        method:
            'mean_std'  均值 + n_std 倍标准差（经典背景上限法）
            'percentile' 百分位法
            'fractal'   含量-面积分形（C-A）单拐点（向后兼容）
            'ca'        C-A 多重分形，返回最高段界（异常下限）
            'robust'    稳健统计法（中位数 + n_std×1.4826×MAD）
            'contrast'  衬值法（以中位数为背景，threshold = 背景 × contrast_k）
        n_std: mean_std / robust 方法的标准差倍数
        percentile: percentile 方法的百分位
        n_breaks: ca 方法的断点数（段数 = n_breaks + 1）
        contrast_k: contrast 方法的衬度倍数
    """
    valid = values[np.isfinite(values)]
    if valid.size == 0:
        return np.nan

    if method == 'mean_std':
        return float(valid.mean() + n_std * valid.std())
    elif method == 'percentile':
        return float(np.percentile(valid, percentile))
    elif method == 'fractal':
        breaks = ca_multifractal_threshold(valid, n_breaks=1)
        return float(breaks[-1])
    elif method == 'ca':
        breaks = ca_multifractal_threshold(valid, n_breaks=n_breaks)
        return float(breaks[-1])
    elif method == 'robust':
        return robust_threshold(valid, k=n_std)
    elif method == 'contrast':
        return contrast_threshold(valid, contrast_k=contrast_k)
    else:
        raise ValueError(f"不支持的阈值方法: {method}")


def ca_multifractal_threshold(values: np.ndarray,
                              n_breaks: int = 2) -> np.ndarray:
    """
    含量-面积（C-A）多重分形模型：在对数-对数空间做分段线性拟合，
    返回各段界对应的含量值（即异常下限候选断点），段数 = n_breaks + 1。

    Returns:
        np.ndarray，长度 n_breaks，按含量升序排列的内部断点值。
        最后一个元素即"异常下限"（背景/过渡/异常 的最高分界）。
    """
    valid = np.sort(values[np.isfinite(values) & (values > 0)])
    if valid.size < 10 or n_breaks < 1:
        return np.array([float(np.percentile(valid, 95))])

    log_c = np.log10(valid)                       # 含量（升序）
    area = np.arange(1, len(valid) + 1)[::-1]     # 含量 >= x 的累计样本数（面积）
    log_a = np.log10(area.astype(float))          # 面积（降序）

    # 候选断点位置：限定在 10%~90% 分位之间；密度随样本量自适应（真实区域化探常上万样点）
    n = len(valid)
    n_cand = max(17, min(40, n // 50))
    candidates = np.unique(np.linspace(int(0.1 * n), int(0.9 * n), n_cand).astype(int))
    candidates = candidates[(candidates > 0) & (candidates < n - 1)]

    def seg_sse(lo, hi):
        """[lo, hi) 区间一次线性回归的残差平方和。"""
        if hi - lo < 3:
            return 0.0
        x = log_c[lo:hi]
        y = log_a[lo:hi]
        coef = np.polyfit(x, y, 1)
        pred = np.polyval(coef, x)
        return float(np.sum((y - pred) ** 2))

    # 动态规划求 n_breaks 个断点，使总 SSE 最小
    break_idx = _optimal_breakpoints(candidates, n, n_breaks, seg_sse)
    # 断点对应含量值（断点索引处的含量），升序
    return np.array([float(valid[b]) for b in break_idx])


def ca_multifractal_classify(values: np.ndarray,
                             n_breaks: int = 2) -> Dict:
    """
    C-A 多重分形异常分级：将每个样本划分到 背景(0) / 过渡(1) / 异常(2)。

    Returns:
        {
          'classes': np.ndarray, 与输入同形的整型标签
          'thresholds': np.ndarray, 各段界含量值（升序）
          'slopes': np.ndarray, 各段对数斜率（D 值，段数 = n_breaks+1）
          'counts': np.ndarray, 各段样本数
        }
    """
    arr = np.asarray(values, dtype=float)
    valid_mask = np.isfinite(arr) & (arr > 0)
    out = np.full(arr.shape, -1, dtype=int)
    if valid_mask.sum() < 10:
        return {'classes': out, 'thresholds': np.array([np.nan]),
                'slopes': np.array([]), 'counts': np.array([])}

    valid = np.sort(arr[valid_mask])
    breaks = ca_multifractal_threshold(valid, n_breaks=n_breaks)  # 内部断点值，升序
    # 段界在 valid 中的索引
    bidx = [int(np.searchsorted(valid, b, side='right')) for b in breaks]
    seg_idx = [0] + bidx + [len(valid)]
    # 计算各段斜率
    log_c = np.log10(valid)
    area = np.arange(1, len(valid) + 1)[::-1]
    log_a = np.log10(area.astype(float))
    slopes = []
    counts = []
    for a, b in zip(seg_idx[:-1], seg_idx[1:]):
        if b - a >= 2:
            coef = np.polyfit(log_c[a:b], log_a[a:b], 1)
            slopes.append(float(coef[0]))
        else:
            slopes.append(np.nan)
        counts.append(b - a)
    # 对有效值分类：0..n_breaks（段数 = n_breaks+1）
    cls_valid = np.searchsorted(bidx, np.arange(len(valid)), side='right')
    full = np.full(arr.shape, -1, dtype=int)
    full[valid_mask] = cls_valid
    thresholds_display = np.concatenate(([0.0], breaks, [valid[-1]]))
    return {
        'classes': full,
        'thresholds': thresholds_display,
        'slopes': np.array(slopes),
        'counts': np.array(counts),
    }


def robust_threshold(values: np.ndarray, k: float = 2.0) -> float:
    """
    稳健统计异常下限：中位数 + k × 1.4826 × MAD。
    对离群值不敏感，适用于高度右偏的化探数据。
    """
    valid = values[np.isfinite(values)]
    if valid.size == 0:
        return np.nan
    med = np.median(valid)
    mad = np.median(np.abs(valid - med))
    return float(med + k * 1.4826 * mad)


def contrast_threshold(values: np.ndarray, contrast_k: float = 1.5) -> float:
    """
    衬值法（衬度法）异常下限：以中位数为背景值，
    threshold = 背景 × contrast_k（默认 1.5，即超过背景 1.5 倍判为异常）。
    """
    valid = values[np.isfinite(values)]
    if valid.size == 0:
        return np.nan
    background = np.median(valid)
    return float(background * contrast_k)


def _optimal_breakpoints(candidates, n_total, n_breaks, seg_sse):
    """
    在候选断点集合中用动态规划求 n_breaks 个内部断点，使分段线性总 SSE 最小。
    段数 = n_breaks + 1，最后一段 [最后一个断点, n_total) 的 SSE 也计入。
    """
    m = len(candidates)
    if m < n_breaks:
        return list(candidates)
    INF = float('inf')
    # dp[j][k] = 前 k 段、且第 k 段终点为 candidates[j] 的最小 SSE
    dp = [[INF] * (n_breaks + 1) for _ in range(m)]
    parent = [[-1] * (n_breaks + 1) for _ in range(m)]
    for j in range(m):
        dp[j][1] = seg_sse(0, candidates[j])
    for kk in range(2, n_breaks + 1):
        for j in range(m):
            best, best_i = INF, -1
            for i in range(j):
                s = dp[i][kk - 1] + seg_sse(candidates[i], candidates[j])
                if s < best:
                    best, best_i = s, i
            dp[j][kk], parent[j][kk] = best, best_i
    # 加上最后一段 [candidates[j], n_total) 的 SSE，选出全局最优终点
    best_total, best_j = INF, -1
    for j in range(m):
        total = dp[j][n_breaks] + seg_sse(candidates[j], n_total)
        if total < best_total:
            best_total, best_j = total, j
    # 回溯全部 n_breaks 个断点
    breaks = []
    cur, kk = best_j, n_breaks
    while kk >= 1:
        breaks.append(candidates[cur])
        if kk == 1:
            break
        cur = parent[cur][kk]
        kk -= 1
    breaks.reverse()
    return breaks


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
    np.fill_diagonal(dist, 0)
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


# --------------------------------------------------------------------------
# R 型聚类 / 因子分析（元素组合 / 探途元素提取）
# --------------------------------------------------------------------------

def varimax(Phi: np.ndarray, gamma: float = 1.0, q: int = 200, tol: float = 1e-6):
    """Kaiser 方差最大化旋转（Varimax）。输入载荷矩阵 (n_vars × n_factors)。"""
    Phi = np.asarray(Phi, dtype=float)
    p, k = Phi.shape
    R = np.eye(k)
    d = 0.0
    for _ in range(q):
        Lambda = Phi @ R
        # 简化迭代公式（Kaiser 标准化）
        u, s, vh = np.linalg.svd(
            Phi.T @ (Lambda ** 3 - (gamma / p) * Lambda @ np.diag(np.diag(Lambda.T @ Lambda)))
        )
        R_new = u @ vh
        d_new = np.sum(s)
        if d_new < d * (1 + tol):
            break
        d = d_new
        R = R_new
    return Phi @ R, R


def r_type_factor_analysis(df: pd.DataFrame,
                           element_cols: List[str],
                           n_factors: Optional[int] = None,
                           rotation: str = 'varimax',
                           standardize: bool = True) -> Dict:
    """
    R 型因子分析（基于相关矩阵的 PCA + Varimax 旋转），用于提取探途元素组合。

    返回:
        {
          'loadings': DataFrame (元素 × 因子) 旋转后因子载荷
          'scores': DataFrame 各样本因子得分
          'eigenvalues': 相关矩阵特征值
          'var_ratio': 各因子方差贡献率
          'cum_ratio': 累计方差贡献率
          'n_factors': 提取因子数
          'factor_elements': dict, 每因子载荷绝对值 > 0.5 的元素组合
        }
    """
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    sub = df[element_cols].apply(pd.to_numeric, errors='coerce').dropna()
    if sub.shape[0] < 3 or sub.shape[1] < 2:
        raise ValueError("R 型因子分析需要至少 3 个样本和 2 个元素列")

    X = sub.values
    if standardize:
        X = StandardScaler().fit_transform(X)

    corr = np.corrcoef(X, rowvar=False)
    eigvals = np.linalg.eigvalsh(corr)
    eigvals = np.sort(eigvals)[::-1]
    if n_factors is None:
        # Kaiser 准则：特征值 > 1 的因子数（保底 2）
        n_factors = max(int((eigvals > 1.0).sum()), 2)
    n_factors = min(n_factors, len(element_cols))

    pca = PCA(n_components=n_factors)
    scores_raw = pca.fit_transform(X)
    loadings = pca.components_.T  # (n_vars × n_factors)
    var_ratio = pca.explained_variance_ratio_

    if rotation == 'varimax':
        loadings, rot = varimax(loadings)
        scores = scores_raw @ rot
    else:
        scores = scores_raw

    load_df = pd.DataFrame(
        loadings, index=element_cols,
        columns=[f"F{i+1}" for i in range(n_factors)]
    )
    score_df = pd.DataFrame(
        scores, index=sub.index,
        columns=[f"F{i+1}" for i in range(n_factors)]
    )

    factor_elements = {}
    for f in load_df.columns:
        strong = load_df.index[load_df[f].abs() > 0.5].tolist()
        factor_elements[f] = strong

    cum = np.cumsum(var_ratio)
    return {
        'loadings': load_df,
        'scores': score_df,
        'eigenvalues': eigvals,
        'var_ratio': var_ratio,
        'cum_ratio': cum,
        'n_factors': n_factors,
        'factor_elements': factor_elements,
    }


def r_type_cluster(df: pd.DataFrame,
                   element_cols: List[str],
                   n_clusters: int = 3,
                   method: str = 'average') -> Dict:
    """
    R 型层次聚类（基于相关系数距离 1-|r|），并返回每个元素的簇标签。
    在已有 hierarchical_cluster 之上，增加 fcluster 切分。
    """
    res = hierarchical_cluster(df, element_cols, n_clusters=n_clusters)
    from scipy.cluster.hierarchy import fcluster
    labels = fcluster(res['linkage'], n_clusters, criterion='maxclust')
    cluster_map = {elem: int(lab) for elem, lab in zip(element_cols, labels)}
    # 按簇归集元素
    clusters = {}
    for elem, lab in cluster_map.items():
        clusters.setdefault(lab, []).append(elem)
    return {**res, 'cluster_labels': cluster_map, 'clusters': clusters}


def pathfinder_combinations(df: pd.DataFrame,
                            element_cols: List[str],
                            n_factors: Optional[int] = None,
                            loading_cut: float = 0.5) -> Dict:
    """
    综合元素组合分析：R 型因子分析 + R 型聚类，提取探途元素组合。

    返回:
        {
          'factor_analysis': r_type_factor_analysis 结果,
          'cluster': r_type_cluster 结果,
          'combinations': dict, 因子/聚类共同给出的元素组合建议
        }
    """
    fa = r_type_factor_analysis(df, element_cols, n_factors=n_factors, rotation='varimax')
    cl = r_type_cluster(df, element_cols, n_clusters=max(2, fa['n_factors']))
    # 组合建议：取各因子强载荷元素并集，并标注其聚类归属
    combos = {}
    for f, elems in fa['factor_elements'].items():
        if elems:
            combos[f] = {
                'elements': elems,
                'clusters': sorted({cl['cluster_labels'][e] for e in elems
                                    if e in cl['cluster_labels']}),
            }
    return {'factor_analysis': fa, 'cluster': cl, 'combinations': combos}
