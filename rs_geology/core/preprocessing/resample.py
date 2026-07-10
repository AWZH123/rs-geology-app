# -*- coding: utf-8 -*-
"""重采样与重投影工具。"""

import numpy as np
from typing import Tuple


def resample_to_shape(arr: np.ndarray, target_shape: Tuple[int, int], order: int = 0) -> np.ndarray:
    """将数组重采样到目标形状。"""
    try:
        from scipy.ndimage import zoom
    except ImportError:
        raise ImportError("需要 scipy")
    factors = [t / s for t, s in zip(target_shape, arr.shape)]
    return zoom(arr, factors, order=order).astype(np.float32)


def reproject_match(src_arr: np.ndarray, src_profile: dict, dst_profile: dict,
                    resampling=None) -> np.ndarray:
    """将源数组重投影到目标 profile 的几何范围。"""
    import rasterio
    from rasterio.warp import reproject, Resampling
    if resampling is None:
        resampling = Resampling.bilinear
    dst_arr = np.empty((dst_profile['height'], dst_profile['width']), dtype=src_arr.dtype)
    reproject(
        source=src_arr,
        destination=dst_arr,
        src_transform=src_profile['transform'],
        src_crs=src_profile.get('crs'),
        dst_transform=dst_profile['transform'],
        dst_crs=dst_profile.get('crs'),
        resampling=resampling,
    )
    return dst_arr.astype(np.float32)
