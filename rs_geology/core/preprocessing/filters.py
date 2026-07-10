# -*- coding: utf-8 -*-
"""
空间滤波工具
- 高斯滤波、中值滤波、均值滤波
- Sobel/Prewitt 边缘检测
"""

import numpy as np
from typing import Optional
import logging

logger = logging.getLogger('rs_geology')


def _validate_band(arr: np.ndarray):
    if arr.ndim != 2:
        raise ValueError("仅支持二维单波段数组")


def gaussian_filter(rs_data_or_band, band: Optional[str] = None, sigma: float = 1.0):
    """高斯滤波。"""
    from scipy.ndimage import gaussian_filter
    if hasattr(rs_data_or_band, 'require_band'):
        arr = rs_data_or_band.require_band(band or rs_data_or_band.names[0])
    else:
        arr = rs_data_or_band
    _validate_band(arr)
    return gaussian_filter(np.nan_to_num(arr), sigma=sigma).astype(np.float32)


def median_filter(rs_data_or_band, band: Optional[str] = None, size: int = 3):
    """中值滤波。"""
    from scipy.ndimage import median_filter
    if hasattr(rs_data_or_band, 'require_band'):
        arr = rs_data_or_band.require_band(band or rs_data_or_band.names[0])
    else:
        arr = rs_data_or_band
    _validate_band(arr)
    return median_filter(np.nan_to_num(arr), size=size).astype(np.float32)


def mean_filter(rs_data_or_band, band: Optional[str] = None, size: int = 3):
    """均值滤波。"""
    from scipy.ndimage import uniform_filter
    if hasattr(rs_data_or_band, 'require_band'):
        arr = rs_data_or_band.require_band(band or rs_data_or_band.names[0])
    else:
        arr = rs_data_or_band
    _validate_band(arr)
    return uniform_filter(np.nan_to_num(arr), size=size).astype(np.float32)


def sobel_filter(rs_data_or_band, band: Optional[str] = None):
    """Sobel 边缘检测。"""
    from scipy.ndimage import sobel
    if hasattr(rs_data_or_band, 'require_band'):
        arr = rs_data_or_band.require_band(band or rs_data_or_band.names[0])
    else:
        arr = rs_data_or_band
    _validate_band(arr)
    return np.abs(sobel(np.nan_to_num(arr))).astype(np.float32)


def apply_to_all_bands(rs_data, filter_func, **kwargs) -> 'RemoteSensingData':
    """
    将滤波函数应用到 RemoteSensingData 的所有波段，返回新的 RemoteSensingData。
    filter_func 签名: filter_func(rs_data_or_band, band=name, **kwargs)
    """
    from ..io.rs_data import RemoteSensingData, BandSet

    new_bands = {}
    for name in rs_data.names:
        new_bands[name] = filter_func(rs_data, band=name, **kwargs)
    bandset = BandSet(bands=new_bands, infos=rs_data.infos.copy(),
                      profile=rs_data.profile.copy(), metadata=rs_data.metadata.copy())
    new_rs = RemoteSensingData(bandset, source=rs_data.source + '_filtered')
    new_rs.record_correction('filter', {'function': filter_func.__name__, 'params': kwargs})
    logger.info(f"完成滤波: {filter_func.__name__}")
    return new_rs
