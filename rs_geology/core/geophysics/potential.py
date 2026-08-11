# -*- coding: utf-8 -*-
"""
重磁位场处理与融合（阶段2 创新点，对齐导师团队深部探测方向）

基于 FFT 在波数域实现常用位场变换，作为深部成矿预测的输入证据层：
  - vertical_derivative   垂向导数（突出浅部/边界）
  - upward_continue       向上延拓（压制浅部、突出区域深部异常）
  - downward_continue     向下延拓（带阻尼，突出浅源细节）
  - reduce_to_pole        磁法化极（RTP）
  - tilt_derivative       倾角导数 TDR（自动勾绘断裂/接触带）

约定：field 为 2D 数组 (H, W)，grid 提供像素尺寸（grid.resolution）；
若 grid 为 None 则默认像素尺寸 = 1。
"""

import numpy as np
from typing import Dict, Optional, Tuple

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    _HAS_MPL = True
except Exception:  # pragma: no cover
    _HAS_MPL = False

from ..ml.evaluation import _set_chinese_font


def _pixel_size(grid, shape):
    if grid is not None:
        res = getattr(grid, 'resolution', None)
        if res is not None:
            return float(res), float(res)
    return 1.0, 1.0


def _wavenumbers(shape, dx, dy):
    """返回波数网格 KX, KY 与径向波数 K = sqrt(KX^2+KY^2)（单位 rad/长度）。"""
    H, W = shape
    kx = np.fft.fftfreq(W, d=dx) * 2 * np.pi
    ky = np.fft.fftfreq(H, d=dy) * 2 * np.pi
    KX, KY = np.meshgrid(kx, ky)
    K = np.sqrt(KX ** 2 + KY ** 2)
    return KX, KY, K


def _fft_apply(field, grid, factor_fn):
    f = np.asarray(field, dtype=np.float64)
    if f.ndim != 2:
        raise ValueError("field 必须为 2D 数组 (H, W)")
    dx, dy = _pixel_size(grid, f.shape)
    KX, KY, K = _wavenumbers(f.shape, dx, dy)
    F = np.fft.fft2(f)
    factor = factor_fn(KX, KY, K)
    out = np.real(np.fft.ifft2(F * factor))
    # 保持原场的均值偏移，避免 DC 漂移
    out = out + (np.mean(f) - np.mean(out))
    return out


def vertical_derivative(field, grid=None, order: int = 1) -> np.ndarray:
    """垂向导数（n 阶）。突出浅部异常与边界。"""
    def fac(KX, KY, K):
        return (1j * K) ** order
    return _fft_apply(field, grid, fac)


def upward_continue(field, grid=None, height: float = 500.0) -> np.ndarray:
    """向上延拓 height（正值，向上远离源），压制浅部高频。"""
    if height <= 0:
        raise ValueError("向上延拓 height 必须为正")
    def fac(KX, KY, K):
        return np.exp(-K * height)
    return _fft_apply(field, grid, fac)


def downward_continue(field, grid=None, height: float = 500.0,
                      alpha: float = 0.02) -> np.ndarray:
    """向下延拓 height（正值，向下靠近源），带 Wiener 阻尼抑制高频发散。"""
    if height <= 0:
        raise ValueError("向下延拓 height 必须为正")
    def fac(KX, KY, K):
        # 理想向下延拓 exp(+K*h) 在高频处不稳定，加阻尼 (1+(α K h)^2) 正则化；
        # 并对 K*h 截断避免 exp 溢出
        Kh = np.clip(K * height, 0.0, 700.0)
        return np.exp(Kh) / (1.0 + (alpha * Kh) ** 2)
    return _fft_apply(field, grid, fac)


def reduce_to_pole(mag: np.ndarray, grid=None,
                   inc: float = 90.0, dec: float = 0.0,
                   mag_inc: Optional[float] = None,
                   mag_dec: Optional[float] = None) -> np.ndarray:
    """
    磁法化极（RTP）：把斜磁化的总磁场异常转换为垂直磁化（相当于位于地磁极），
    使异常中心与场源水平位置一致，便于断裂/岩体解译。

    采用波数域方向余弦算子（经典磁位场换算）：
        filter = (Lm·iKx + Mm·iKy + Nm·K) / (L0·iKx + M0·iKy + N0·K)
    其中 (L,M,N) 为场/磁化方向的方向余弦。
    当 inc=mag_inc=90° 时 filter≡1（恒等）。
    """
    mag_inc = inc if mag_inc is None else mag_inc
    mag_dec = dec if mag_dec is None else mag_dec
    m = np.asarray(mag, dtype=np.float64)
    if m.ndim != 2:
        raise ValueError("mag 必须为 2D 数组")
    dx, dy = _pixel_size(grid, m.shape)
    KX, KY, K = _wavenumbers(m.shape, dx, dy)

    def _dir_cos(i, d):
        i = np.deg2rad(i); d = np.deg2rad(d)
        return np.cos(i) * np.cos(d), np.cos(i) * np.sin(d), np.sin(i)

    L0, M0, N0 = _dir_cos(inc, dec)
    Lm, Mm, Nm = _dir_cos(mag_inc, mag_dec)

    den = (1j * KX * L0) + (1j * KY * M0) + (N0 * K)
    num = (1j * KX * Lm) + (1j * KY * Mm) + (Nm * K)
    filt = np.zeros_like(den, dtype=complex)
    mask = np.abs(den) > 1e-12
    filt[mask] = num[mask] / den[mask]
    # DC 分量保持原值
    F = np.fft.fft2(m)
    out = np.real(np.fft.ifft2(F * filt))
    out = out + (np.mean(m) - np.mean(out))
    return out


def tilt_derivative(field, grid=None) -> np.ndarray:
    """倾角导数 TDR = arctan(垂向导数 / 水平梯度模)，范围 [-90°, 90°]，断裂/接触带处过零。"""
    f = np.asarray(field, dtype=np.float64)
    dx, dy = _pixel_size(grid, f.shape)
    KX, KY, K = _wavenumbers(f.shape, dx, dy)
    F = np.fft.fft2(f)
    Vz = np.real(np.fft.ifft2((1j * K) * F))
    Vx = np.real(np.fft.ifft2((1j * KX) * F))
    Vy = np.real(np.fft.ifft2((1j * KY) * F))
    horizontal = np.sqrt(Vx ** 2 + Vy ** 2)
    # 避免除零：小值处取 0
    with np.errstate(invalid='ignore', divide='ignore'):
        tilt = np.degrees(np.arctan2(Vz, horizontal + 1e-12))
    return tilt


def plot_potential(field: np.ndarray, title: str = '位场变换', cmap: str = 'jet'):
    """绘制位场/变换结果的 matplotlib Figure。"""
    if not _HAS_MPL:
        return None
    _set_chinese_font()
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(field, cmap=cmap)
    ax.set_title(title)
    ax.set_xticks([]); ax.set_yticks([])
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    return fig
