# -*- coding: utf-8 -*-
"""
辐射定标与大气校正
- Landsat TOA 反射率
- 暗像元法 DOS 简化大气校正
"""

import numpy as np
import logging
from pathlib import Path
from typing import Dict, Optional

logger = logging.getLogger('rs_geology')


def _parse_landsat_mtl(mtl_path: Path) -> Dict:
    """解析 Landsat MTL 文本，提取反射率增益/偏移、太阳高度角等。"""
    params = {}
    with open(mtl_path, 'r', encoding='utf-8', errors='ignore') as f:
        text = f.read()

    import re
    # 太阳高度角
    m = re.search(r'SUN_ELEVATION\s*=\s*([\d\.]+)', text)
    params['sun_elevation'] = float(m.group(1)) if m else 90.0

    # 反射率增益/偏移（按波段）
    params['reflectance_mult'] = {}
    params['reflectance_add'] = {}
    for b in range(1, 12):
        m_mult = re.search(rf'REFLECTANCE_MULT_BAND_{b}\s*=\s*([\-\d\.Ee]+)', text)
        m_add = re.search(rf'REFLECTANCE_ADD_BAND_{b}\s*=\s*([\-\d\.Ee]+)', text)
        if m_mult and m_add:
            params['reflectance_mult'][b] = float(m_mult.group(1))
            params['reflectance_add'][b] = float(m_add.group(1))
    return params


def toa_reflectance_landsat(dn_band: np.ndarray, band_number: int,
                            mult: float, add: float,
                            sun_elevation_deg: float = 90.0) -> np.ndarray:
    """
    Landsat TOA 反射率计算。
    ρ_TOA = (M_Q * DN + A_Q) / sin(sun_elevation)
    """
    sun_elevation_rad = np.radians(sun_elevation_deg)
    toa = (mult * dn_band + add) / np.sin(sun_elevation_rad)
    return np.clip(toa, 0, 1)


def apply_landsat_toa(rs_data, mtl_path: Optional[Path] = None) -> 'RemoteSensingData':
    """对 Landsat 数据做 TOA 反射率转换，返回新的 RemoteSensingData。"""
    from ..io.rs_data import RemoteSensingData, BandSet

    folder = rs_data.metadata.get('folder')
    if mtl_path is None and folder:
        mtls = list(Path(folder).glob('*MTL*.txt'))
        if mtls:
            mtl_path = mtls[0]
    if mtl_path is None:
        raise FileNotFoundError("未找到 Landsat MTL 文件，无法做 TOA 反射率转换")

    params = _parse_landsat_mtl(Path(mtl_path))
    sun_elev = params['sun_elevation']

    new_bands = {}
    for name in rs_data.names:
        # 尝试从波段名解析 Landsat 波段号
        band_num = None
        if name.startswith('B'):
            try:
                band_num = int(name[1:])
            except ValueError:
                pass
        if band_num is None or band_num not in params['reflectance_mult']:
            new_bands[name] = rs_data.bands[name].copy()
            continue
        mult = params['reflectance_mult'][band_num]
        add = params['reflectance_add'][band_num]
        new_bands[name] = toa_reflectance_landsat(
            rs_data.bands[name], band_num, mult, add, sun_elev)

    bandset = BandSet(bands=new_bands, infos=rs_data.infos.copy(),
                      profile=rs_data.profile.copy(), metadata=rs_data.metadata.copy())
    new_rs = RemoteSensingData(bandset, source=rs_data.source + '_TOA')
    new_rs.record_correction('TOA_reflectance', {'mtl': str(mtl_path)})
    logger.info("完成 Landsat TOA 反射率转换")
    return new_rs


def dos_atmospheric_correction(rs_data, dark_pixel_pct: float = 1.0,
                                rayleigh: bool = False) -> 'RemoteSensingData':
    """
    暗像元法（DOS）简化大气校正。
    对每个波段取暗像元（最低 percentile 像元）作为大气路径辐射，整体减去。
    """
    from ..io.rs_data import RemoteSensingData, BandSet

    new_bands = {}
    for name, arr in rs_data.bands.items():
        valid = arr[np.isfinite(arr)]
        if valid.size == 0:
            new_bands[name] = arr.copy()
            continue
        dark_value = np.percentile(valid, dark_pixel_pct)
        corrected = arr - dark_value
        corrected[corrected < 0] = 0
        new_bands[name] = corrected

    bandset = BandSet(bands=new_bands, infos=rs_data.infos.copy(),
                      profile=rs_data.profile.copy(), metadata=rs_data.metadata.copy())
    new_rs = RemoteSensingData(bandset, source=rs_data.source + '_DOS')
    new_rs.record_correction('DOS', {'dark_pixel_pct': dark_pixel_pct})
    logger.info("完成 DOS 大气校正")
    return new_rs
