# -*- coding: utf-8 -*-
"""
PCA / MNF / Crosta 技术
- 标准 PCA
- 最小噪声分离 MNF
- Crosta 技术：按目标波段子集 PCA，用特征向量符号解释异常主成分
"""

import numpy as np
import logging
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger('rs_geology')


def _random_sample_pixels(data_cube: np.ndarray, max_pixels: int = 50000) -> np.ndarray:
    """从图像中随机采样像元用于 PCA/MNF，避免大图像内存爆炸。"""
    bands, rows, cols = data_cube.shape
    total = rows * cols
    flat = data_cube.reshape(bands, total).T
    valid_mask = np.all(np.isfinite(flat), axis=1)
    flat = flat[valid_mask]
    if flat.shape[0] > max_pixels:
        rng = np.random.default_rng(42)
        idx = rng.choice(flat.shape[0], max_pixels, replace=False)
        flat = flat[idx]
    return flat


def pca_transform(rs_data, band_names: Optional[List[str]] = None,
                  max_pixels: int = 50000,
                  n_components: Optional[int] = None,
                  standardize: bool = False) -> Tuple[np.ndarray, Dict]:
    """
    对指定波段做 PCA。
    返回 (pc_image (n_pc, H, W), info_dict)
    info_dict 包含 eigenvalues, eigenvectors, explained_variance_ratio, loadings

    Args:
        n_components: 保留的主成分数，默认保留全部。
        standardize: 是否基于相关系数矩阵（标准化后方差为1）做 PCA。
    """
    names = band_names or rs_data.names
    if len(names) < 2:
        raise ValueError(f"PCA 至少需要 2 个波段，当前只有 {len(names)} 个")
    data = rs_data.bandset.subset(names).stack()  # (n_bands, H, W)
    bands, rows, cols = data.shape

    X = _random_sample_pixels(data, max_pixels)
    if X.shape[0] < 2:
        raise ValueError(f"有效像元数 {X.shape[0]} 不足，无法进行 PCA（至少需要 2 个）")
    if X.shape[0] < bands:
        raise ValueError(f"有效像元数 {X.shape[0]} 少于波段数 {bands}，无法估计完整协方差矩阵")

    mean = X.mean(axis=0)
    X_centered = X - mean
    std = X.std(axis=0) if standardize else np.ones(bands)
    std[std == 0] = 1.0
    X_scaled = X_centered / std

    cov = np.cov(X_scaled, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]

    total_var = eigenvalues.sum()
    explained_ratio = eigenvalues / (total_var + 1e-12)

    n_components = n_components or bands
    n_components = max(1, min(n_components, bands))
    eigenvalues = eigenvalues[:n_components]
    eigenvectors = eigenvectors[:, :n_components]

    # 分块投影整幅图，避免一次性展开大矩阵
    from ..preprocessing.block import block_windows
    pc_image = np.full((n_components, rows, cols), np.nan, dtype=np.float32)
    for r0, r1, c0, c1 in block_windows((rows, cols), block_size=1024):
        block = data[:, r0:r1, c0:c1]
        block_flat = block.reshape(bands, -1).T
        valid = np.all(np.isfinite(block_flat), axis=1)
        block_pc = np.full((block_flat.shape[0], n_components), np.nan, dtype=np.float32)
        block_scaled = (block_flat[valid] - mean) / std
        block_pc[valid] = block_scaled @ eigenvectors
        pc_image[:, r0:r1, c0:c1] = block_pc.T.reshape(n_components, r1 - r0, c1 - c0)

    loadings = eigenvectors * np.sqrt(eigenvalues)

    info = {
        'band_names': names,
        'mean': mean,
        'std': std,
        'eigenvalues': eigenvalues,
        'eigenvectors': eigenvectors,
        'explained_variance_ratio': explained_ratio,
        'loadings': loadings,
        'method': 'PCA',
        'standardize': standardize,
        'n_components': n_components,
    }
    return pc_image, info


def mnf_transform(rs_data, band_names: Optional[List[str]] = None,
                  max_pixels: int = 50000,
                  n_components: Optional[int] = None) -> Tuple[np.ndarray, Dict]:
    """
    最小噪声分离 (MNF) 变换。
    1. 噪声协方差估计（基于相邻像元差分）
    2. 白化
    3. PCA

    Args:
        n_components: 保留的 MNF 成分数，默认保留全部。
    """
    names = band_names or rs_data.names
    if len(names) < 2:
        raise ValueError(f"MNF 至少需要 2 个波段，当前只有 {len(names)} 个")
    data = rs_data.bandset.subset(names).stack()
    bands, rows, cols = data.shape

    # 噪声估计：相邻像元差分
    diff_r = data[:, 1:, :] - data[:, :-1, :]
    diff_c = data[:, :, 1:] - data[:, :, :-1]
    noise_samples = np.hstack([
        diff_r.reshape(bands, -1),
        diff_c.reshape(bands, -1),
    ]).T
    noise_cov = np.cov(noise_samples, rowvar=False)
    noise_cov += np.eye(bands) * 1e-6

    try:
        eigvals_n, eigvecs_n = np.linalg.eigh(noise_cov)
        W = eigvecs_n @ np.diag(1.0 / np.sqrt(eigvals_n + 1e-9))
    except np.linalg.LinAlgError:
        logger.warning("噪声协方差矩阵奇异，回退到 PCA")
        return pca_transform(rs_data, band_names, max_pixels)

    # 分块白化并采集样本，避免一次性展开大矩阵
    from ..preprocessing.block import block_windows
    rng = np.random.default_rng(42)
    collected = []
    needed = max_pixels
    for r0, r1, c0, c1 in block_windows((rows, cols), block_size=1024):
        block = data[:, r0:r1, c0:c1]
        block_flat = block.reshape(bands, -1).T
        valid = np.all(np.isfinite(block_flat), axis=1)
        if valid.sum() == 0:
            continue
        white_block = block_flat[valid] @ W
        if needed > 0:
            n = min(needed, white_block.shape[0])
            idx = rng.choice(white_block.shape[0], n, replace=False)
            collected.append(white_block[idx])
            needed -= n
    X = np.vstack(collected) if collected else np.zeros((1, bands), dtype=np.float32)
    if X.shape[0] < 2:
        raise ValueError(f"有效像元数 {X.shape[0]} 不足，无法进行 MNF（至少需要 2 个）")
    if X.shape[0] < bands:
        raise ValueError(f"有效像元数 {X.shape[0]} 少于波段数 {bands}，无法估计完整协方差矩阵")

    # 对白化数据统一去均值，保证 PCA 估计与整图投影使用同一中心
    white_mean = X.mean(axis=0)
    X_centered = X - white_mean
    cov = np.cov(X_centered, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]

    n_components = n_components or bands
    n_components = max(1, min(n_components, bands))
    eigenvalues = eigenvalues[:n_components]
    eigenvectors = eigenvectors[:, :n_components]

    # 分块 MNF 投影
    pc_image = np.full((n_components, rows, cols), np.nan, dtype=np.float32)
    for r0, r1, c0, c1 in block_windows((rows, cols), block_size=1024):
        block = data[:, r0:r1, c0:c1]
        block_flat = block.reshape(bands, -1).T
        valid = np.all(np.isfinite(block_flat), axis=1)
        block_pc = np.full((block_flat.shape[0], n_components), np.nan, dtype=np.float32)
        if valid.any():
            white = block_flat[valid] @ W
            block_pc[valid] = (white - white_mean) @ eigenvectors
        pc_image[:, r0:r1, c0:c1] = block_pc.T.reshape(n_components, r1 - r0, c1 - c0)

    info = {
        'band_names': names,
        'eigenvalues': eigenvalues,
        'eigenvectors': eigenvectors,
        'explained_variance_ratio': eigenvalues / (eigenvalues.sum() + 1e-12),
        'method': 'MNF',
        'noise_whitening': W,
        'n_components': n_components,
    }
    return pc_image, info


def select_pc_by_loading(info: Dict, band_index: int, sign: str = 'positive',
                         top_k: int = 3) -> List[int]:
    """
    根据 Crosta 技术选择主成分。
    对目标波段 band_index，找 loadings 符号为 sign 的主成分。
    """
    loadings = info['loadings']  # (n_bands, n_pc)
    n_pc = loadings.shape[1]
    scores = []
    for pc_idx in range(n_pc):
        val = loadings[band_index, pc_idx]
        if sign == 'positive' and val > 0:
            scores.append((pc_idx, val))
        elif sign == 'negative' and val < 0:
            scores.append((pc_idx, abs(val)))
    scores.sort(key=lambda x: x[1], reverse=True)
    return [idx for idx, _ in scores[:top_k]]


def crosta_pca(rs_data, target_band_names: List[str],
               max_pixels: int = 50000,
               n_components: Optional[int] = None,
               hydroxyl_pc_idx: Optional[int] = None,
               iron_pc_idx: Optional[int] = None,
               hydroxyl_sign: str = 'negative',
               iron_sign: str = 'positive') -> Tuple[np.ndarray, Dict]:
    """
    Crosta 技术：对目标波段子集做 PCA，并按特征向量符号提取异常。
    返回 (combined_score, info)

    Args:
        hydroxyl_sign: 羟基主成分在 SWIR 波段上的 loading 符号，默认 'negative'。
        iron_sign: 铁染主成分在 Red/NIR 波段上的 loading 符号，默认 'positive'。
    """
    pc_image, info = pca_transform(rs_data, target_band_names, max_pixels, n_components=n_components)

    band_names = info['band_names']
    loadings = info['loadings']

    def _index(name):
        return band_names.index(name)

    # 羟基/粘土通常与 SWIR 波段负相关，铁染与 Red/NIR 正相关
    # 优先按波长语义查找波段，再回退到常见名称
    if hydroxyl_pc_idx is None:
        swir_name = rs_data.find_band_by_role('swir1')
        if swir_name and swir_name in band_names:
            hydroxyl_pc_idx = select_pc_by_loading(info, _index(swir_name), sign=hydroxyl_sign, top_k=1)
            hydroxyl_pc_idx = hydroxyl_pc_idx[0] if hydroxyl_pc_idx else 1
        else:
            hydroxyl_pc_idx = 1
    if iron_pc_idx is None:
        red_name = rs_data.find_band_by_role('red')
        if red_name and red_name in band_names:
            iron_pc_idx = select_pc_by_loading(info, _index(red_name), sign=iron_sign, top_k=1)
            iron_pc_idx = iron_pc_idx[0] if iron_pc_idx else 0
        else:
            iron_pc_idx = 0

    hydroxyl_score = pc_image[hydroxyl_pc_idx]
    iron_score = pc_image[iron_pc_idx]

    # 归一化并合并
    h_norm = (hydroxyl_score - np.nanmean(hydroxyl_score)) / (np.nanstd(hydroxyl_score) + 1e-9)
    i_norm = (iron_score - np.nanmean(iron_score)) / (np.nanstd(iron_score) + 1e-9)
    combined = (h_norm + i_norm) / 2.0

    info['hydroxyl_pc_idx'] = hydroxyl_pc_idx
    info['iron_pc_idx'] = iron_pc_idx
    info['hydroxyl_sign'] = hydroxyl_sign
    info['iron_sign'] = iron_sign
    info['loadings_band_index'] = {name: _index(name) for name in band_names}
    return combined, info
