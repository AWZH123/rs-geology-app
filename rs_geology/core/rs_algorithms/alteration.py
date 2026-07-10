# -*- coding: utf-8 -*-
"""
综合蚀变信息提取与分级
"""

import numpy as np
import logging
from typing import Tuple

logger = logging.getLogger('rs_geology')


def anomaly_levels(data: np.ndarray, method: str = 'mean_std',
                   n_std: Tuple[float, float] = (1.0, 2.0),
                   percentiles: Tuple[float, float] = (80.0, 95.0),
                   n_classes: int = 3) -> np.ndarray:
    """
    将连续异常值分为 n_classes 级。
    method: 'mean_std', 'percentile', 'otsu'
    返回分类图（0=背景，1=低级，2=高级...）
    """
    valid = data[np.isfinite(data)]
    if valid.size == 0:
        return np.zeros_like(data, dtype=np.uint8)

    if method == 'mean_std':
        mean = valid.mean()
        std = valid.std()
        thresholds = [mean + n_std[0] * std, mean + n_std[1] * std]
    elif method == 'percentile':
        thresholds = list(np.percentile(valid, percentiles))
    elif method == 'otsu':
        try:
            from skimage.filters import threshold_multiotsu
            thresholds = list(threshold_multiotsu(valid, classes=n_classes + 1))
        except (ImportError, ValueError):
            logger.warning("otsu 阈值计算失败（可能是常量输入），回退到 percentile 阈值")
            thresholds = list(np.percentile(valid, percentiles))
    else:
        raise ValueError(f"不支持的阈值方法: {method}")

    levels = np.zeros_like(data, dtype=np.uint8)
    for i, t in enumerate(sorted(thresholds)):
        levels[data > t] = i + 1
    return levels


def comprehensive_alteration(rs_data,
                             iron_index: str = 'iron_oxide_1',
                             hydroxyl_index: str = 'hydroxyl_clay',
                             veg_mask: bool = True,
                             water_mask: bool = True,
                             method: str = 'mean_std',
                             n_std: Tuple[float, float] = (1.0, 2.0)) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    综合蚀变提取。
    返回 (iron_levels, hydroxyl_levels, combined_levels)
    """
    from .indices import compute_index

    iron = compute_index(rs_data, iron_index)
    hydroxyl = compute_index(rs_data, hydroxyl_index)

    mask = np.ones(rs_data.shape, dtype=bool)
    if veg_mask:
        try:
            from .ndvi import vegetation_mask
            mask &= ~vegetation_mask(rs_data)
        except Exception as e:
            logger.debug(f"植被掩膜失败: {e}")
    if water_mask:
        try:
            from .ndvi import water_mask
            mask &= ~water_mask(rs_data)
        except Exception as e:
            logger.debug(f"水体掩膜失败: {e}")

    iron_masked = np.where(mask, iron, np.nan)
    hydroxyl_masked = np.where(mask, hydroxyl, np.nan)

    iron_levels = anomaly_levels(iron_masked, method=method, n_std=n_std)
    hydroxyl_levels = anomaly_levels(hydroxyl_masked, method=method, n_std=n_std)

    combined_score = (iron_masked + hydroxyl_masked) / 2.0
    combined_score_masked = np.where(mask, combined_score, np.nan)
    combined_levels = anomaly_levels(combined_score_masked, method=method, n_std=n_std)

    return iron_levels, hydroxyl_levels, combined_levels
