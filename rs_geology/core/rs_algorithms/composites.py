# -*- coding: utf-8 -*-
"""彩色合成工具。"""

import numpy as np
from typing import Optional


def _stretch_band(arr: np.ndarray, stretch: str, percentile: float) -> np.ndarray:
    arr = arr.astype(np.float32, copy=True)
    valid = arr[np.isfinite(arr)]
    if valid.size == 0:
        return np.zeros_like(arr)

    if stretch == 'percentile':
        lo, hi = np.percentile(valid, [percentile, 100 - percentile])
    elif stretch == 'linear':
        lo, hi = valid.min(), valid.max()
    else:
        lo, hi = valid.min(), valid.max()

    if hi - lo < 1e-9:
        return np.zeros_like(arr)
    return np.clip((arr - lo) / (hi - lo), 0, 1)


def rgb_composite(rs_data, r_band: str, g_band: str, b_band: str,
                  stretch: str = 'percentile', percentile: float = 2,
                  brightness: float = 1.0, contrast: float = 1.0) -> np.ndarray:
    """
    自定义 RGB 彩色合成。
    返回 (H, W, 3) 的 float32 数组，值域 [0, 1]。
    """
    r = _stretch_band(rs_data.require_band(r_band), stretch, percentile)
    g = _stretch_band(rs_data.require_band(g_band), stretch, percentile)
    b = _stretch_band(rs_data.require_band(b_band), stretch, percentile)

    if contrast != 1.0:
        r = np.clip(0.5 + (r - 0.5) * contrast, 0, 1)
        g = np.clip(0.5 + (g - 0.5) * contrast, 0, 1)
        b = np.clip(0.5 + (b - 0.5) * contrast, 0, 1)

    if brightness != 1.0:
        r = np.clip(r * brightness, 0, 1)
        g = np.clip(g * brightness, 0, 1)
        b = np.clip(b * brightness, 0, 1)

    return np.stack([r, g, b], axis=-1).astype(np.float32)


def false_color_composite(rs_data) -> np.ndarray:
    """标准假彩色合成：SWIR1-NIR-Red。优先按波长语义查找，回退到常见名称。"""
    swir1 = rs_data.find_band_by_role('swir1') or 'B6'
    nir = rs_data.find_band_by_role('nir') or 'B5'
    red = rs_data.find_band_by_role('red') or 'B4'
    return rgb_composite(rs_data, swir1, nir, red, stretch='percentile', percentile=2)


def single_band_view(rs_data, band: str, cmap: str = 'gray',
                     stretch: str = 'percentile', percentile: float = 2) -> np.ndarray:
    """单波段视图，返回归一化数据。"""
    return _stretch_band(rs_data.require_band(band), stretch, percentile)
