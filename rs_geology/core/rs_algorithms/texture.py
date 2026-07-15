# -*- coding: utf-8 -*-
"""
纹理分析（GLCM）
- 对比度、差异性、同质性、能量、相关性、熵、ASM
- 支持单波段/多波段批量计算
"""

import numpy as np
import logging
from typing import Dict, List, Optional

logger = logging.getLogger('rs_geology')


TEXTURE_FEATURES = ['contrast', 'dissimilarity', 'homogeneity', 'energy', 'correlation', 'ASM']


def _normalize_to_uint8(arr: np.ndarray) -> np.ndarray:
    """将数组归一化到 0-255 uint8，用于 GLCM。"""
    valid = arr[np.isfinite(arr)]
    if valid.size == 0:
        return np.zeros_like(arr, dtype=np.uint8)
    vmin, vmax = valid.min(), valid.max()
    if vmax == vmin:
        return np.zeros_like(arr, dtype=np.uint8)
    normalized = (arr - vmin) / (vmax - vmin) * 255
    normalized = np.clip(normalized, 0, 255)
    return normalized.astype(np.uint8)


def glcm_features(arr: np.ndarray, distances: List[int] = None,
                  angles: List[float] = None, levels: int = 256,
                  features: List[str] = None) -> Dict[str, np.ndarray]:
    """
    计算 GLCM 纹理特征。
    arr: 输入二维数组
    distances: 像素距离列表，默认 [1]
    angles: 角度列表（弧度），默认 [0, pi/4, pi/2, 3pi/4]
    levels: 灰度级数，默认 256
    features: 要计算的特征列表
    返回 {feature_name: 2D array}
    """
    try:
        from skimage.feature import graycomatrix, graycoprops
    except ImportError:
        raise ImportError("GLCM 纹理分析需要 scikit-image")

    if distances is None:
        distances = [1]
    if angles is None:
        angles = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
    if features is None:
        features = TEXTURE_FEATURES

    img = _normalize_to_uint8(arr)
    glcm = graycomatrix(img, distances=distances, angles=angles, levels=levels,
                        symmetric=True, normed=True)

    result = {}
    for feat in features:
        if feat in ['contrast', 'dissimilarity', 'homogeneity', 'energy', 'correlation', 'ASM']:
            # graycoprops 返回 (n_distances, n_angles)，这里取平均
            prop = graycoprops(glcm, feat)
            result[feat] = float(np.mean(prop))
        elif feat == 'entropy':
            # GLCM 熵
            p = glcm / (glcm.sum() + 1e-9)
            entropy = -np.sum(p * np.log2(p + 1e-9))
            result[feat] = float(entropy)
    return result


def glcm_texture_image(arr: np.ndarray, window_size: int = 7,
                       distances: List[int] = None,
                       angles: List[float] = None,
                       feature: str = 'contrast') -> np.ndarray:
    """
    计算逐窗口 GLCM 纹理特征图。
    arr: 输入二维数组
    window_size: 滑动窗口大小（奇数）
    feature: 要计算的特征名
    返回与 arr 同形状的纹理图。
    """
    try:
        from skimage.feature import graycomatrix, graycoprops
    except ImportError:
        raise ImportError("GLCM 纹理分析需要 scikit-image")

    if distances is None:
        distances = [1]
    if angles is None:
        angles = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]

    if window_size % 2 == 0:
        window_size += 1
    half = window_size // 2
    h, w = arr.shape
    output = np.full((h, w), np.nan, dtype=np.float32)

    img = _normalize_to_uint8(arr)

    for i in range(half, h - half):
        for j in range(half, w - half):
            window = img[i - half:i + half + 1, j - half:j + half + 1]
            try:
                glcm = graycomatrix(window, distances=distances, angles=angles,
                                    levels=256, symmetric=True, normed=True)
                if feature == 'entropy':
                    p = glcm / (glcm.sum() + 1e-9)
                    val = -np.sum(p * np.log2(p + 1e-9))
                else:
                    prop = graycoprops(glcm, feature)
                    val = np.mean(prop)
                output[i, j] = val
            except Exception:
                output[i, j] = np.nan
    return output


def texture_features_for_rs(rs_data, band_name: Optional[str] = None,
                            window_size: int = 7, feature: str = 'contrast') -> np.ndarray:
    """对 RemoteSensingData 的指定波段计算纹理特征图。"""
    if band_name is None:
        band_name = rs_data.find_band_by_role('nir') or rs_data.names[0]
    arr = rs_data.require_band(band_name)
    return glcm_texture_image(arr, window_size=window_size, feature=feature)
