# -*- coding: utf-8 -*-
"""
层次分析法 (Analytic Hierarchy Process, AHP)
- 构建判断矩阵
- 计算特征向量权重
- 一致性检验 (CI, RI, CR)
- 加权综合成矿有利度
"""

import numpy as np
import logging
from typing import Dict, List, Optional

logger = logging.getLogger('rs_geology')


# 随机一致性指标 RI (Saaty)
RI_TABLE = {
    1: 0.00, 2: 0.00, 3: 0.58, 4: 0.90, 5: 1.12,
    6: 1.24, 7: 1.32, 8: 1.41, 9: 1.45, 10: 1.49,
}


def build_pairwise_matrix(criteria: List[str],
                          comparisons: Optional[Dict[str, float]] = None) -> np.ndarray:
    """
    构建两两比较判断矩阵。
    comparisons: {'criterion1/criterion2': 3.0, ...}，表示前者比后者重要 3 倍
    """
    n = len(criteria)
    matrix = np.ones((n, n), dtype=np.float32)
    if comparisons:
        idx = {c: i for i, c in enumerate(criteria)}
        for pair, value in comparisons.items():
            a, b = pair.split('/')
            i, j = idx[a], idx[b]
            matrix[i, j] = value
            matrix[j, i] = 1.0 / value
    return matrix


def ahp_weights(matrix: np.ndarray) -> Dict:
    """
    计算 AHP 权重和一致性检验指标。
    返回 {'weights', 'max_eigenvalue', 'ci', 'ri', 'cr', 'consistent'}
    """
    n = matrix.shape[0]
    eigenvalues, eigenvectors = np.linalg.eig(matrix)
    max_idx = np.argmax(eigenvalues.real)
    max_eigenvalue = float(eigenvalues[max_idx].real)
    weights = eigenvectors[:, max_idx].real
    weights = weights / weights.sum()

    ci = (max_eigenvalue - n) / (n - 1) if n > 1 else 0.0
    ri = RI_TABLE.get(n, 1.49)
    cr = ci / ri if ri > 0 else 0.0

    return {
        'weights': weights.astype(np.float32),
        'max_eigenvalue': float(max_eigenvalue),
        'ci': float(ci),
        'ri': float(ri),
        'cr': float(cr),
        'consistent': cr < 0.1,
    }


def ahp_pipeline(criteria: List[str],
                 comparisons: Optional[Dict[str, float]] = None,
                 evidence_layers: Optional[Dict[str, np.ndarray]] = None,
                 normalize_layers: bool = True) -> Dict:
    """
    AHP 完整流程：计算权重并加权综合证据图层。
    evidence_layers: 每个准则对应的证据图层（值越大越有利）
    normalize_layers: 是否在综合前将每个图层归一化到 [0, 1]
    """
    matrix = build_pairwise_matrix(criteria, comparisons)
    result = ahp_weights(matrix)
    weights = result['weights']

    logger.info(f"AHP 权重: {dict(zip(criteria, weights.tolist()))}")
    logger.info(f"AHP CR={result['cr']:.3f}, 一致性通过={result['consistent']}")

    output = None
    if evidence_layers is not None:
        layers = []
        for i, c in enumerate(criteria):
            layer = evidence_layers[c].astype(np.float32)
            if normalize_layers:
                valid = np.isfinite(layer)
                if valid.any():
                    vmin, vmax = layer[valid].min(), layer[valid].max()
                    if vmax > vmin:
                        layer = np.where(valid, (layer - vmin) / (vmax - vmin), 0.0)
            layers.append(layer * weights[i])
        output = np.sum(np.stack(layers, axis=0), axis=0)

    result['criteria'] = criteria
    result['matrix'] = matrix
    result['evidence_layers'] = evidence_layers
    result['favorability'] = output
    return result


def suggest_comparisons(criteria: List[str]) -> Dict[str, float]:
    """生成默认相等重要性的比较对，方便用户修改。"""
    comparisons = {}
    for i in range(len(criteria)):
        for j in range(i + 1, len(criteria)):
            comparisons[f"{criteria[i]}/{criteria[j]}"] = 1.0
    return comparisons
