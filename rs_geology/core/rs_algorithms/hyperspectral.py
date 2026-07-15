# -*- coding: utf-8 -*-
"""
高光谱分析工具
- 连续统去除 (Continuum Removal)
- 光谱特征拟合 (Spectral Feature Fitting, SFF)
- 支持从 RemoteSensingData 提取有序光谱立方体
"""

import numpy as np
import logging
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger('rs_geology')


def get_spectral_cube(rs_data, band_names: Optional[List[str]] = None) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    将 RemoteSensingData 转为 (n_bands, height, width) 光谱立方体，
    按波长升序排列。
    返回 cube, wavelengths, band_names。
    """
    from ..io.rs_data import BandInfo

    band_names = band_names or rs_data.names
    entries = []
    for name in band_names:
        info = rs_data.infos.get(name)
        wavelength = info.wavelength if info else None
        if wavelength is None:
            logger.warning(f"波段 {name} 缺少波长信息，跳过")
            continue
        entries.append((wavelength, name))

    if len(entries) < 3:
        raise ValueError("至少需要 3 个有波长信息的波段才能进行高光谱分析")

    entries.sort(key=lambda x: x[0])
    wavelengths = np.array([w for w, _ in entries], dtype=np.float32)
    sorted_names = [n for _, n in entries]
    cube = np.stack([rs_data.bands[n] for n in sorted_names], axis=0)
    return cube, wavelengths, sorted_names


def _continuum_hull_single(spectrum: np.ndarray, wavelengths: np.ndarray) -> np.ndarray:
    """对单条光谱计算连续统包络线（凸包）。"""
    n = len(spectrum)
    hull = np.zeros(n, dtype=np.float32)

    # 凸包算法：从左侧开始，找使斜率最大的点
    current = 0
    hull[current] = spectrum[current]
    while current < n - 1:
        max_slope = -np.inf
        next_idx = current + 1
        for j in range(current + 1, n):
            slope = (spectrum[j] - spectrum[current]) / (wavelengths[j] - wavelengths[current])
            if slope > max_slope:
                max_slope = slope
                next_idx = j
        # 线性插值填充 current 到 next_idx 之间的包络值
        for k in range(current, next_idx + 1):
            t = (wavelengths[k] - wavelengths[current]) / (wavelengths[next_idx] - wavelengths[current])
            hull[k] = spectrum[current] + t * (spectrum[next_idx] - spectrum[current])
        current = next_idx
    return hull


def continuum_removal(cube: np.ndarray, wavelengths: np.ndarray,
                      num_workers: int = 1) -> np.ndarray:
    """
    对光谱立方体做连续统去除。
    cube: (n_bands, height, width)
    返回与 cube 同形状的连续统去除结果。
    """
    n_bands, h, w = cube.shape
    cr = np.empty_like(cube, dtype=np.float32)
    spectra = cube.reshape(n_bands, -1).T  # (n_pixels, n_bands)
    result = np.empty_like(spectra, dtype=np.float32)

    for i in range(spectra.shape[0]):
        spec = spectra[i]
        # 处理 NaN/无效值
        valid_mask = np.isfinite(spec)
        if not valid_mask.all():
            # 对缺失值做简单线性插值
            spec = spec.copy()
            idx = np.arange(len(spec))
            spec[~valid_mask] = np.interp(idx[~valid_mask], idx[valid_mask], spec[valid_mask])
        hull = _continuum_hull_single(spec, wavelengths)
        with np.errstate(divide='ignore', invalid='ignore'):
            result[i] = np.where(hull > 0, spec / hull, 0.0)
        result[i][~valid_mask] = np.nan

    cr = result.T.reshape(n_bands, h, w)
    return cr


def _sff_fit_pixel(image_cr: np.ndarray, reference_cr: np.ndarray) -> Tuple[float, float]:
    """
    对单个像元光谱与参考光谱做最小二乘拟合。
    image_cr, reference_cr: (n_bands,) 连续统去除后的光谱
    返回 (scale, rms_error)
    """
    valid = np.isfinite(image_cr) & np.isfinite(reference_cr)
    if valid.sum() < 3:
        return np.nan, np.nan
    y = image_cr[valid]
    x = reference_cr[valid]
    # 最小二乘: y = scale * x
    denom = np.sum(x * x)
    if denom == 0:
        return np.nan, np.nan
    scale = np.sum(x * y) / denom
    residual = y - scale * x
    rms = np.sqrt(np.mean(residual ** 2))
    return scale, rms


def sff_mapping(cube: np.ndarray, wavelengths: np.ndarray,
                references: Dict[str, np.ndarray],
                continuum_remove: bool = True) -> Dict[str, Dict[str, np.ndarray]]:
    """
    光谱特征拟合填图。
    cube: (n_bands, height, width)
    references: {name: reference_spectrum (n_bands,)}
    返回 {name: {'fit': scale_image, 'rms': rms_image}}
    """
    n_bands, h, w = cube.shape
    if continuum_remove:
        cube_cr = continuum_removal(cube, wavelengths)
    else:
        cube_cr = cube

    spectra = cube_cr.reshape(n_bands, -1).T
    results = {}
    for ref_name, ref_spec in references.items():
        if len(ref_spec) != n_bands:
            raise ValueError(f"参考光谱 {ref_name} 长度 {len(ref_spec)} 与数据波段数 {n_bands} 不一致")
        ref_cr = ref_spec
        if continuum_remove:
            ref_cr = continuum_removal(ref_spec.reshape(-1, 1, 1), wavelengths).squeeze()

        fit = np.empty(spectra.shape[0], dtype=np.float32)
        rms = np.empty(spectra.shape[0], dtype=np.float32)
        for i in range(spectra.shape[0]):
            fit[i], rms[i] = _sff_fit_pixel(spectra[i], ref_cr)
        results[ref_name] = {
            'fit': fit.reshape(h, w),
            'rms': rms.reshape(h, w),
        }
        logger.info(f"SFF 完成: {ref_name}")
    return results


def sff_from_rs(rs_data, references: Dict[str, np.ndarray],
                band_names: Optional[List[str]] = None,
                continuum_remove: bool = True) -> Dict[str, Dict[str, np.ndarray]]:
    """从 RemoteSensingData 直接执行 SFF。"""
    cube, wavelengths, _ = get_spectral_cube(rs_data, band_names)
    return sff_mapping(cube, wavelengths, references, continuum_remove=continuum_remove)
