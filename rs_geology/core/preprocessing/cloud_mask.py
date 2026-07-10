# -*- coding: utf-8 -*-
"""
云掩膜工具
- Landsat QA 像素解析
- Sentinel-2 SCL 分类解析
"""

import numpy as np
from pathlib import Path
from typing import Optional
import logging

logger = logging.getLogger('rs_geology')


# Landsat Collection 2 QA_PIXEL 位定义
# https://www.usgs.gov/media/files/landsat-8-9-olitirs-collection-2-level-2-data-format-control-book
LANDSAT_QA_BITS = {
    'fill': 0,
    'dilated_cloud': 1,
    'cirrus': 2,
    'cloud': 3,
    'cloud_shadow': 4,
    'snow': 5,
    'clear': 6,
    'water': 7,
}


def _get_bit(arr, bit):
    return ((arr.astype(np.uint16) >> bit) & 1).astype(bool)


def landsat_qa_mask(qa_band: np.ndarray,
                    mask_cloud: bool = True,
                    mask_cloud_shadow: bool = True,
                    mask_snow: bool = False,
                    mask_dilated_cloud: bool = True,
                    mask_cirrus: bool = True) -> np.ndarray:
    """
    从 Landsat QA_PIXEL 波段生成掩膜。
    返回 True 表示“可用/无云”，False 表示“ masked out”。
    """
    mask = np.ones_like(qa_band, dtype=bool)
    if mask_dilated_cloud:
        mask &= ~_get_bit(qa_band, LANDSAT_QA_BITS['dilated_cloud'])
    if mask_cirrus:
        mask &= ~_get_bit(qa_band, LANDSAT_QA_BITS['cirrus'])
    if mask_cloud:
        mask &= ~_get_bit(qa_band, LANDSAT_QA_BITS['cloud'])
    if mask_cloud_shadow:
        mask &= ~_get_bit(qa_band, LANDSAT_QA_BITS['cloud_shadow'])
    if mask_snow:
        mask &= ~_get_bit(qa_band, LANDSAT_QA_BITS['snow'])
    # 同时去掉 fill
    mask &= ~_get_bit(qa_band, LANDSAT_QA_BITS['fill'])
    return mask


def sentinel2_scl_mask(scl_band: np.ndarray,
                       classes_to_mask: Optional[list] = None) -> np.ndarray:
    """
    从 Sentinel-2 SCL 波段生成掩膜。
    返回 True 表示“可用”，False 表示“需要掩膜”。
    SCL 类别：0=NO_DATA, 1=SATURATED, 2=DARK, 3=SHADOW, 4=VEGETATION,
              5=BARE_SOIL, 6=WATER, 7=LOW_CLOUD, 8=MED_CLOUD, 9=HIGH_CLOUD,
              10=THIN_CIRRUS, 11=SNOW
    """
    if classes_to_mask is None:
        classes_to_mask = [0, 1, 3, 7, 8, 9, 10]
    mask = np.ones_like(scl_band, dtype=bool)
    for cls in classes_to_mask:
        mask &= (scl_band != cls)
    return mask


def apply_mask(rs_data, mask: np.ndarray, mask_value: float = np.nan) -> 'RemoteSensingData':
    """
    将二值掩膜应用到 RemoteSensingData 的所有波段。
    mask: True 表示保留，False 表示置为 mask_value。
    """
    from ..io.rs_data import RemoteSensingData, BandSet

    new_bands = {}
    for name, arr in rs_data.bands.items():
        new_arr = arr.copy().astype(np.float32)
        new_arr[~mask] = mask_value
        new_bands[name] = new_arr

    bandset = BandSet(bands=new_bands, infos=rs_data.infos.copy(),
                      profile=rs_data.profile.copy(), metadata=rs_data.metadata.copy())
    new_rs = RemoteSensingData(bandset, source=rs_data.source + '_masked')
    new_rs.record_correction('cloud_mask', {'masked_pixels': int(np.sum(~mask))})
    logger.info(f"完成云掩膜，掩膜像元数: {np.sum(~mask)}")
    return new_rs
