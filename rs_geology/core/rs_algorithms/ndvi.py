# -*- coding: utf-8 -*-
"""植被/水体指数。"""

import numpy as np
from typing import Tuple, Optional


def compute_ndvi(rs_data, nir_band: Optional[str] = None, red_band: Optional[str] = None,
                 eps: float = 1e-9) -> np.ndarray:
    nir_name = nir_band or rs_data.find_band_by_role('nir') or 'B5'
    red_name = red_band or rs_data.find_band_by_role('red') or 'B4'
    nir = rs_data.require_band(nir_name)
    red = rs_data.require_band(red_name)
    return (nir - red) / (nir + red + eps)


def vegetation_mask(rs_data, nir_band: Optional[str] = None, red_band: Optional[str] = None,
                    threshold: float = 0.3) -> np.ndarray:
    ndvi = compute_ndvi(rs_data, nir_band, red_band)
    return ndvi > threshold


def water_mask(rs_data, green_band: Optional[str] = None, nir_band: Optional[str] = None,
               threshold: float = 0.3, use_mndwi: bool = True,
               swir_band: Optional[str] = None) -> np.ndarray:
    green_name = green_band or rs_data.find_band_by_role('green') or 'B3'
    green = rs_data.require_band(green_name)
    if use_mndwi:
        swir_name = swir_band or rs_data.find_band_by_role('swir1') or 'B6'
        swir = rs_data.require_band(swir_name)
        mndwi = (green - swir) / (green + swir + 1e-9)
        return mndwi > threshold
    else:
        nir_name = nir_band or rs_data.find_band_by_role('nir') or 'B5'
        nir = rs_data.require_band(nir_name)
        ndwi = (green - nir) / (green + nir + 1e-9)
        return ndwi > threshold


def compute_evi(rs_data, nir_band: Optional[str] = None, red_band: Optional[str] = None,
                blue_band: Optional[str] = None, eps: float = 1e-9) -> np.ndarray:
    nir_name = nir_band or rs_data.find_band_by_role('nir') or 'B5'
    red_name = red_band or rs_data.find_band_by_role('red') or 'B4'
    blue_name = blue_band or rs_data.find_band_by_role('blue') or 'B2'
    nir = rs_data.require_band(nir_name)
    red = rs_data.require_band(red_name)
    blue = rs_data.require_band(blue_name)
    return 2.5 * (nir - red) / (nir + 6.0 * red - 7.5 * blue + 1.0 + eps)
