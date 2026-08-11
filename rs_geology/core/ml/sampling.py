# -*- coding: utf-8 -*-
"""
负样本科学采样（矿产预测关键且易被忽视的一步）
============================================
矿产预测正样本（已知矿点）极少且空间聚集，负样本若随机均匀撒点会带来两类问题：
  1) 与正样本过近 → 标签模糊、泄漏；
  2) 负样本自身空间自相关 → 高估模型泛化（AUC 虚高）。

提供三种策略：
  - background：网格内随机撒点，排除正样本缓冲区（默认 3 像元）；
  - geological_disadvantage：偏向「成矿不利区」（低证据/低三位一体）撒点；
  - decluster：先大量候选 → KMeans 空间聚类 → 取簇心，降低负样本空间自相关。
"""

from typing import Dict, List, Optional, Tuple

import numpy as np


def geo_coords_to_pixels(coords: np.ndarray, grid) -> np.ndarray:
    """地理坐标 (x,y) → 像素 (row, col)。无网格原样返回。"""
    coords = np.asarray(coords, dtype=np.float64)
    if grid is None or coords.size == 0:
        return coords
    aff = grid.transform()
    cols = (coords[:, 0] - aff.c) / aff.a - 0.5
    rows = (coords[:, 1] - aff.f) / aff.e - 0.5
    return np.stack([rows, cols], axis=1)


def _random_pixels(h: int, w: int, n: int, rng) -> np.ndarray:
    r = rng.integers(0, h, n)
    c = rng.integers(0, w, n)
    return np.stack([r, c], axis=1)


def _exclude_near(cand: np.ndarray, pos: np.ndarray, radius: float) -> np.ndarray:
    if len(pos) == 0:
        return cand
    keep = []
    for p in cand:
        d = np.sqrt(((pos - p) ** 2).sum(axis=1))
        if d.min() > radius:
            keep.append(p)
    return np.asarray(keep, dtype=int) if keep else np.empty((0, 2), dtype=int)


def _unique_rows(arr: np.ndarray) -> np.ndarray:
    if arr.shape[0] == 0:
        return arr
    arr = np.round(arr).astype(int)
    seen = set()
    out = []
    for r in arr:
        key = (int(r[0]), int(r[1]))
        if key not in seen:
            seen.add(key)
            out.append(r)
    return np.asarray(out, dtype=int)


def sample_negative_points(pos_px: np.ndarray,
                           grid_shape: Tuple[int, int],
                           n_neg: int,
                           strategy: str = 'background',
                           exclude_radius: float = 3.0,
                           rng=None,
                           decluster_k: Optional[int] = None,
                           low_evidence_map: Optional[np.ndarray] = None
                           ) -> np.ndarray:
    """
    返回负样本像素坐标 (M,2)，每行 (row, col)。

    strategy: 'background' | 'geological_disadvantage' | 'decluster'
    """
    rng = rng or np.random.default_rng(0)
    h, w = grid_shape
    pos = np.atleast_2d(np.asarray(pos_px, dtype=np.float64))

    if strategy == 'geological_disadvantage' and low_evidence_map is None:
        strategy = 'background'

    if strategy == 'decluster':
        k = int(decluster_k) if decluster_k else max(2, n_neg)
        cand_n = max(k * 5, n_neg * 5)
        cand = _exclude_near(_random_pixels(h, w, cand_n, rng), pos, exclude_radius)
        if len(cand) >= k:
            from sklearn.cluster import KMeans
            km = KMeans(n_clusters=k, n_init=5,
                        random_state=int(rng.integers(1_000_000)))
            km.fit(cand)
            cent = np.round(km.cluster_centers_).astype(int)
            cent[:, 0] = np.clip(cent[:, 0], 0, h - 1)
            cent[:, 1] = np.clip(cent[:, 1], 0, w - 1)
            neg = _unique_rows(cent)
        else:
            neg = cand[:n_neg]
    else:
        neg = _sample_background(h, w, pos, n_neg, exclude_radius, rng,
                                 low_evidence_map if strategy == 'geological_disadvantage' else None)
    return np.asarray(neg, dtype=int)


def _sample_background(h, w, pos, n_neg, exclude_radius, rng, low_ev=None):
    out = []
    tries = 0
    max_tries = (h * w) * 5 + 1000
    while len(out) < n_neg and tries < max_tries:
        tries += 1
        p = np.array([rng.integers(0, h), rng.integers(0, w)])
        if len(pos):
            d = np.sqrt(((pos - p) ** 2).sum(axis=1)).min()
            if d <= exclude_radius:
                continue
        if low_ev is not None:
            r, c = int(p[0]), int(p[1])
            if 0 <= r < low_ev.shape[0] and 0 <= c < low_ev.shape[1]:
                accept = float(low_ev[r, c])
                if rng.random() > accept:
                    continue
        out.append(p)
    return np.asarray(out, dtype=int) if out else np.empty((0, 2), dtype=int)


def nearest_min_distances(neg_px: np.ndarray, pos_px: np.ndarray) -> Dict:
    """每个负样本到最近正样本的距离统计（验证缓冲区有效性）。"""
    neg = np.atleast_2d(np.asarray(neg_px, dtype=np.float64))
    pos = np.atleast_2d(np.asarray(pos_px, dtype=np.float64))
    if len(neg) == 0:
        return {'n_neg': 0, 'mean': float('nan'), 'min': float('nan')}
    d = np.sqrt(((neg[:, None, :] - pos[None, :, :]) ** 2).sum(axis=2)).min(axis=1)
    return {'n_neg': len(neg), 'mean': float(d.mean()), 'min': float(d.min())}


def sampling_summary(pos_px: np.ndarray, neg_px: np.ndarray,
                     grid_shape) -> Dict:
    pos = np.atleast_2d(np.asarray(pos_px, dtype=np.float64))
    nd = nearest_min_distances(neg_px, pos)
    # 负样本自身空间去相关程度：平均最近邻距离
    neg = np.atleast_2d(np.asarray(neg_px, dtype=np.float64))
    if len(neg) > 1:
        nn = np.sqrt(((neg[:, None, :] - neg[None, :, :]) ** 2).sum(axis=2))
        np.fill_diagonal(nn, np.inf)
        nn_mean = float(nn.min(axis=1).mean())
    else:
        nn_mean = float('nan')
    return {
        'n_pos': len(pos),
        'n_neg': nd['n_neg'],
        'neg_mean_dist_to_pos': nd['mean'],
        'neg_min_dist_to_pos': nd['min'],
        'neg_mean_nearest_neighbour': nn_mean,
        'grid_shape': list(grid_shape),
    }


def plot_sampling(pos_px: np.ndarray, neg_px: np.ndarray,
                  grid_shape, low_evidence_map=None,
                  title: str = '负样本科学采样') -> 'plt.Figure':
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    h, w = grid_shape
    fig, ax = plt.subplots(figsize=(8, 7))
    if low_evidence_map is not None:
        ax.imshow(low_evidence_map, cmap='gray', alpha=0.6, extent=(0, w, h, 0))
    else:
        ax.imshow(np.zeros((h, w)), cmap='gray', alpha=0.2, extent=(0, w, h, 0))
    pos = np.atleast_2d(np.asarray(pos_px, float))
    neg = np.atleast_2d(np.asarray(neg_px, float))
    if len(pos):
        ax.plot(pos[:, 1], pos[:, 0], 'r*', markersize=11, label='正样本(已知矿点)')
    if len(neg):
        ax.plot(neg[:, 1], neg[:, 0], 'bo', markersize=5, label='负样本')
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.set_title(title)
    ax.set_xlabel('列 (col)')
    ax.set_ylabel('行 (row)')
    ax.legend(loc='upper right')
    fig.tight_layout()
    return fig
