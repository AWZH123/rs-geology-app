# -*- coding: utf-8 -*-
"""
时间序列变化检测
- 差值/比值变化检测
- 指数趋势分析（单波段/指数时间序列）
- 多期影像变化阈值分割
"""

import numpy as np
import logging
from typing import Dict, List, Optional

logger = logging.getLogger('rs_geology')


def difference_change(before: np.ndarray, after: np.ndarray,
                      threshold: Optional[float] = None) -> np.ndarray:
    """
    差值变化检测。
    返回变化幅度图（after - before）。
    若给定 threshold，返回二值变化图（变化为 1，未变化为 0）。
    """
    diff = after.astype(np.float32) - before.astype(np.float32)
    if threshold is None:
        return diff
    binary = np.abs(diff) > threshold
    return binary.astype(np.uint8)


def ratio_change(before: np.ndarray, after: np.ndarray,
                 threshold: Optional[float] = None) -> np.ndarray:
    """
    比值变化检测。
    返回比值图（after / before）。
    若给定 threshold，返回二值变化图（|ratio - 1| > threshold）。
    """
    with np.errstate(divide='ignore', invalid='ignore'):
        ratio = np.where(before != 0, after.astype(np.float32) / before.astype(np.float32), np.nan)
    if threshold is None:
        return ratio
    binary = np.abs(ratio - 1.0) > threshold
    return binary.astype(np.uint8)


def cva_change(before: np.ndarray, after: np.ndarray,
               threshold: Optional[float] = None) -> np.ndarray:
    """
    变化向量分析（Change Vector Analysis）。
    before, after: (n_bands, height, width) 或多波段 stacked (height, width, n_bands)
    返回变化强度图。
    """
    diff = after.astype(np.float32) - before.astype(np.float32)
    if diff.ndim == 3:
        magnitude = np.sqrt(np.sum(diff ** 2, axis=0))
    else:
        magnitude = np.abs(diff)
    if threshold is None:
        return magnitude
    binary = magnitude > threshold
    return binary.astype(np.uint8)


def temporal_trend(images: List[np.ndarray]) -> Dict:
    """
    时间序列趋势分析。
    images: 按时间排序的影像列表
    返回 {'slope': 逐像元线性趋势, 'mean': 均值, 'std': 标准差}
    """
    stack = np.stack(images, axis=0).astype(np.float32)
    n = len(images)
    x = np.arange(n)
    mean = np.nanmean(stack, axis=0)
    std = np.nanstd(stack, axis=0)

    # 最小二乘斜率
    x_mean = np.mean(x)
    y_mean = np.nanmean(stack, axis=0)
    numerator = np.nansum((x[:, None, None] - x_mean) * (stack - y_mean[None, :, :]), axis=0)
    denominator = np.sum((x - x_mean) ** 2)
    slope = numerator / denominator
    return {'slope': slope, 'mean': mean, 'std': std}


def otsu_threshold(arr: np.ndarray) -> float:
    """Otsu 阈值。"""
    try:
        from skimage.filters import threshold_otsu
    except ImportError:
        raise ImportError("Otsu 阈值需要 scikit-image")
    valid = arr[np.isfinite(arr)].ravel()
    if valid.size == 0:
        return 0.0
    return threshold_otsu(valid)


def change_detection_summary(change_map: np.ndarray) -> Dict:
    """变化检测结果统计。"""
    total = change_map.size
    changed = int(np.sum(change_map))
    unchanged = total - changed
    return {
        'total_pixels': total,
        'changed_pixels': changed,
        'unchanged_pixels': unchanged,
        'change_ratio': changed / total if total else 0.0,
    }
