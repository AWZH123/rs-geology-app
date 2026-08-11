# -*- coding: utf-8 -*-
"""
三维深部成矿预测（阶段2 创新点，对齐导师团队"三维探测增储"方向）

将地表/深部证据层沿深度方向堆叠为体素网格 (H, W, D)，用已训练的二维模型
（训练时把"深度"作为最后一个特征列）预测每个体素的有利度概率，
输出最大投影图与各深度切片，支撑深部成矿结构面刻画与三维增储。

关键约定：volume_predict_map 在预测时会在每个体素特征向量末尾补一个"深度"特征，
因此训练模型时，训练样本的特征列必须是 [现有证据特征..., 深度]。
"""

import numpy as np
from typing import Dict, List, Optional, Sequence, Tuple

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    _HAS_MPL = True
except Exception:  # pragma: no cover
    _HAS_MPL = False

from ..ml.evaluation import _set_chinese_font


class VolumeGrid:
    """三维体素网格：在二维 UnifiedGrid 基础上增加深度维度。"""

    def __init__(self, bounds: Tuple[float, float, float, float],
                 resolution: float, depth_values: Sequence[float],
                 crs: str = 'EPSG:4326'):
        self.bounds = tuple(bounds)
        self.resolution = float(resolution)
        self.depth_values = np.asarray(depth_values, dtype=np.float32)
        minx, miny, maxx, maxy = bounds
        self.width = int(round((maxx - minx) / resolution))
        self.height = int(round((maxy - miny) / resolution))
        if self.width < 1 or self.height < 1:
            raise ValueError("研究区范围过小或分辨率过大，无法构建体素网格")
        self.crs = crs

    @property
    def shape(self) -> Tuple[int, int, int]:
        return (self.height, self.width, len(self.depth_values))

    def depth_index(self, depth: float) -> int:
        return int(np.argmin(np.abs(self.depth_values - depth)))


def make_volume_grid(bounds: Tuple[float, float, float, float],
                     resolution: float,
                     depth_top: float,
                     depth_bottom: float,
                     n_layers: int,
                     crs: str = 'EPSG:4326') -> VolumeGrid:
    """在 [depth_top, depth_bottom] 等间距生成 n_layers 个深度层，构建体素网格。"""
    if n_layers < 1:
        raise ValueError("深度层数必须 >= 1")
    depth_values = np.linspace(depth_top, depth_bottom, n_layers).astype(np.float32)
    return VolumeGrid(bounds, resolution, depth_values, crs=crs)


def build_volume_stack(feature_dict: Dict[str, np.ndarray],
                       depth_values: Sequence[float],
                       grid_shape: Tuple[int, int]) -> np.ndarray:
    """
    由证据层字典构建体素特征栈 (H, W, D, n_features)。

    每个值可以是：
      - 2D 数组 (H, W)：沿深度方向复制（地表证据恒定假设）
      - 3D 数组 (H, W, D)：本身已是深度变化证据（如物探反演的随深变化体）

    返回 (H, W, D, n_features)，特征顺序与 feature_dict 插入顺序一致。
    """
    depth_values = np.asarray(depth_values, dtype=np.float32)
    D = len(depth_values)
    H, W = grid_shape
    names = list(feature_dict.keys())
    if not names:
        raise ValueError("feature_dict 为空，无法构建体素栈")
    arrays = []
    for name in names:
        arr = np.asarray(feature_dict[name])
        if arr.ndim == 2:
            if arr.shape != (H, W):
                raise ValueError(f"证据层 '{name}' 形状 {arr.shape} 与网格 {(H, W)} 不符")
            arrays.append(np.broadcast_to(arr[:, :, None], (H, W, D)).copy())
        elif arr.ndim == 3:
            if arr.shape != (H, W, D):
                raise ValueError(f"证据层 '{name}' 深度形状 {arr.shape} 与 (H,W,D)={(H,W,D)} 不符")
            arrays.append(arr)
        else:
            raise ValueError(f"证据层 '{name}' 维度 {arr.ndim} 非法（仅支持 2D/3D）")
    return np.stack(arrays, axis=-1).astype(np.float32)


def volume_predict_map(model, feature_stack: np.ndarray,
                       depth_values: Sequence[float],
                       scaler=None,
                       nodata_mask: Optional[np.ndarray] = None,
                       depth_feature: bool = True) -> np.ndarray:
    """
    用训练好的二维模型预测三维体素有利度概率图 (H, W, D)。

    约定：训练时样本特征列最后是"深度"，预测时本函数会在每个体素特征向量
    末尾补上该深度层的深度值，再由 scaler 一并变换后预测。
    """
    if feature_stack.ndim != 4:
        raise ValueError("feature_stack 必须为 4D: (H, W, D, n_features)")
    H, W, D, n = feature_stack.shape
    depth_values = np.asarray(depth_values, dtype=np.float32)
    if D != len(depth_values):
        raise ValueError("深度层数与 depth_values 长度不一致")
    probs = np.full((H, W, D), np.nan, dtype=np.float32)
    for d, depth in enumerate(depth_values):
        flat = feature_stack[:, :, d, :].reshape(-1, n)
        if depth_feature:
            depth_col = np.full((flat.shape[0], 1), float(depth), dtype=np.float32)
            flat = np.concatenate([flat, depth_col], axis=1)
        valid = np.all(np.isfinite(flat), axis=1)
        if nodata_mask is not None:
            valid &= ~nodata_mask.ravel()
        if valid.any():
            x = flat[valid]
            if scaler is not None:
                x = scaler.transform(x)
            p = model.predict_proba(x)[:, 1]
            out = probs[:, :, d].ravel()
            out[valid] = p
            probs[:, :, d] = out.reshape(H, W)
    return probs


def volume_max_projection(vol: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """返回沿深度的最大有利度投影图与对应深度层索引图。"""
    if vol.ndim != 3:
        raise ValueError("vol 必须为 3D (H,W,D)")
    with np.errstate(invalid='ignore'):
        maxp = np.nanmax(vol, axis=2)
        argmax = np.nanargmax(np.where(np.isnan(vol), -np.inf, vol), axis=2)
    return maxp, argmax.astype(np.int32)


def volume_vertical_profile(vol: np.ndarray,
                            row: int,
                            col: int) -> np.ndarray:
    """提取某个平面位置 (row, col) 沿深度的有利度剖面。"""
    return vol[row, col, :]


def plot_volume_slices(vol: np.ndarray,
                       depth_values: Sequence[float],
                       max_proj: Optional[np.ndarray] = None,
                       title: str = '三维深部有利度预测',
                       cmap: str = 'jet',
                       n_cols: int = 4) -> Optional[object]:
    """绘制各深度切片 + 最大投影图的 matplotlib Figure。"""
    if not _HAS_MPL:
        return None
    _set_chinese_font()
    depth_values = np.asarray(depth_values, dtype=np.float32)
    D = len(depth_values)
    ncols = min(n_cols, D + 1)
    nrows = int(np.ceil((D + 1) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 3.0 * nrows),
                             constrained_layout=True)
    axes = np.atleast_1d(axes).ravel()
    for d in range(D):
        ax = axes[d]
        im = ax.imshow(vol[:, :, d], cmap=cmap, vmin=0, vmax=1)
        ax.set_title(f'{depth_values[d]:.0f} m')
        ax.set_xticks([]); ax.set_yticks([])
    mp = max_proj if max_proj is not None else volume_max_projection(vol)[0]
    ax = axes[D]
    ax.imshow(mp, cmap=cmap, vmin=0, vmax=1)
    ax.set_title('最大投影')
    ax.set_xticks([]); ax.set_yticks([])
    for ax in axes[D + 1:]:
        ax.axis('off')
    fig.colorbar(im, ax=axes[:D + 1].tolist(), fraction=0.046, pad=0.04,
                 label='有利度')
    fig.suptitle(title)
    return fig


def plot_depth_profile(vol: np.ndarray,
                       depth_values: Sequence[float],
                       rows_cols: Optional[List[Tuple[int, int]]] = None,
                       sample: int = 5,
                       title: str = '沿深度的有利度剖面') -> Optional[object]:
    """绘制若干平面位置沿深度的有利度剖面曲线。"""
    if not _HAS_MPL:
        return None
    _set_chinese_font()
    depth_values = np.asarray(depth_values, dtype=np.float32)
    H, W, D = vol.shape
    if rows_cols is None:
        rng = np.random.default_rng(0)
        rs = rng.integers(0, H, size=sample)
        cs = rng.integers(0, W, size=sample)
        rows_cols = list(zip(rs.tolist(), cs.tolist()))
    fig, ax = plt.subplots(figsize=(6, 4))
    for (r, c) in rows_cols:
        prof = vol[r, c, :]
        ax.plot(depth_values, prof, marker='o', label=f'({r},{c})')
    ax.set_xlabel('深度 (m)'); ax.set_ylabel('有利度')
    ax.set_title(title); ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig
