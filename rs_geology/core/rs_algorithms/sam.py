# -*- coding: utf-8 -*-
"""
光谱角制图 (Spectral Angle Mapper) 与端元提取
"""

import numpy as np
import logging
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger('rs_geology')


def _normalize_spectra(spectra: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    """对每行光谱做 L2 归一化。"""
    norm = np.linalg.norm(spectra, axis=1, keepdims=True)
    return spectra / (norm + eps)


def spectral_angle_mapper(rs_data, endmember: np.ndarray,
                          band_names: Optional[List[str]] = None,
                          eps: float = 1e-9) -> np.ndarray:
    """
    单端元 SAM。
    endmember: 与 band_names 顺序对应的一维光谱向量。
    返回弧度制的光谱角图。
    """
    names = band_names or rs_data.names
    data = rs_data.bandset.subset(names).stack()  # (n_bands, H, W)
    bands, rows, cols = data.shape

    em = np.asarray(endmember, dtype=np.float32).reshape(1, -1)
    em_norm = _normalize_spectra(em)

    # 分块计算光谱角，避免一次性展开大矩阵
    from ..preprocessing.block import block_windows
    result = np.full((rows, cols), np.nan, dtype=np.float32)
    for r0, r1, c0, c1 in block_windows((rows, cols), block_size=1024):
        block = data[:, r0:r1, c0:c1]
        block_flat = block.reshape(bands, -1).T
        valid = np.all(np.isfinite(block_flat), axis=1)
        if not valid.any():
            continue
        pixel_norm = _normalize_spectra(block_flat[valid])
        cos_theta = np.clip(np.sum(pixel_norm * em_norm, axis=1), -1.0, 1.0)
        angles = np.arccos(cos_theta)
        block_result = result[r0:r1, c0:c1].ravel()
        block_result[valid] = angles
        result[r0:r1, c0:c1] = block_result.reshape(r1 - r0, c1 - c0)
    return result


def spectral_angle_mapper_multi(rs_data, endmembers: Dict[str, np.ndarray],
                                band_names: Optional[List[str]] = None) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """
    多端元 SAM 分类。
    返回 (分类标签图, 每个端元的角度图字典)
    """
    angle_maps = {}
    for name, em in endmembers.items():
        angle_maps[name] = spectral_angle_mapper(rs_data, em, band_names)

    valid_mask = np.isfinite(next(iter(angle_maps.values())))
    stacked = np.stack([np.nan_to_num(v, nan=np.inf) for v in angle_maps.values()], axis=0)
    labels = np.full(stacked.shape[1:], -1, dtype=np.int16)
    labels[valid_mask] = np.argmin(stacked[:, valid_mask], axis=0)

    return labels, angle_maps


def ppi_endmembers(rs_data, n_endmembers: int = 5, n_iterations: int = 1000,
                   band_names: Optional[List[str]] = None,
                   max_pixels: int = 50000) -> Tuple[np.ndarray, np.ndarray]:
    """
    像元纯度指数 (Pixel Purity Index, PPI) 端元提取简化版。
    返回 (端元光谱数组 (n_endmembers, n_bands), 端元像元索引)
    """
    names = band_names or rs_data.names
    data = rs_data.bandset.subset(names).stack()
    bands, rows, cols = data.shape
    flat = data.reshape(bands, -1).T
    valid_mask = np.all(np.isfinite(flat), axis=1)
    valid_flat = flat[valid_mask]

    if valid_flat.shape[0] > max_pixels:
        rng = np.random.default_rng(42)
        idx = rng.choice(valid_flat.shape[0], max_pixels, replace=False)
        sample = valid_flat[idx]
    else:
        sample = valid_flat

    n = sample.shape[0]
    scores = np.zeros(n, dtype=np.int32)
    rng = np.random.default_rng(123)

    # 白化数据
    centered = sample - sample.mean(axis=0)
    cov = np.cov(centered, rowvar=False)
    try:
        eigvals, eigvecs = np.linalg.eigh(cov)
        W = eigvecs @ np.diag(1.0 / np.sqrt(eigvals + 1e-9))
        white = centered @ W
    except np.linalg.LinAlgError:
        white = centered

    for _ in range(n_iterations):
        vec = rng.normal(size=white.shape[1])
        vec = vec / (np.linalg.norm(vec) + 1e-9)
        proj = white @ vec
        scores[np.argmax(proj)] += 1
        scores[np.argmin(proj)] += 1

    top_idx = np.argsort(scores)[-n_endmembers:]
    endmembers = sample[top_idx]
    return endmembers, top_idx


def nfindr_endmembers(rs_data, n_endmembers: int = 5,
                      band_names: Optional[List[str]] = None,
                      max_pixels: int = 5000) -> np.ndarray:
    """
    N-FINDR 端元提取简化版。
    在随机采样子集中迭代寻找单形体积最大的端元。
    """
    names = band_names or rs_data.names
    data = rs_data.bandset.subset(names).stack()
    bands, rows, cols = data.shape
    flat = data.reshape(bands, -1).T
    valid_mask = np.all(np.isfinite(flat), axis=1)
    valid_flat = flat[valid_mask]

    if valid_flat.shape[0] > max_pixels:
        rng = np.random.default_rng(42)
        idx = rng.choice(valid_flat.shape[0], max_pixels, replace=False)
        sample = valid_flat[idx]
    else:
        sample = valid_flat

    # 去均值并降维到 n_endmembers-1
    centered = sample - sample.mean(axis=0)
    cov = np.cov(centered, rowvar=False)
    eigvals, eigvecs = np.linalg.eigh(cov)
    idx = np.argsort(eigvals)[::-1]
    proj = centered @ eigvecs[:, idx[:n_endmembers - 1]]

    rng = np.random.default_rng(7)
    em_idx = rng.choice(proj.shape[0], n_endmembers, replace=False)

    def volume(pts):
        M = np.vstack([pts.T, np.ones(pts.shape[0])])
        return abs(np.linalg.det(M))

    current_vol = volume(proj[em_idx])
    improved = True
    max_iter = 1000
    it = 0
    while improved and it < max_iter:
        improved = False
        it += 1
        for i in range(n_endmembers):
            for j in range(proj.shape[0]):
                if j in em_idx:
                    continue
                new_idx = em_idx.copy()
                new_idx[i] = j
                new_vol = volume(proj[new_idx])
                if new_vol > current_vol:
                    current_vol = new_vol
                    em_idx = new_idx
                    improved = True
                    break
            if improved:
                break

    return sample[em_idx]
