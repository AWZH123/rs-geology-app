# -*- coding: utf-8 -*-
"""
裁剪与掩膜工具
- 按像素窗口裁剪
- 按矢量 AOI 裁剪（Shapefile/GeoJSON）
"""

import numpy as np
from pathlib import Path
from typing import List, Optional, Tuple, Union
import logging

logger = logging.getLogger('rs_geology')


def subset_by_window(rs_data, window: Tuple[int, int, int, int]) -> 'RemoteSensingData':
    """
    按像素窗口裁剪 RemoteSensingData。
    window: (row_start, row_end, col_start, col_end)
    """
    from ..io.rs_data import RemoteSensingData, BandSet

    r0, r1, c0, c1 = window
    rows, cols = rs_data.shape
    r0 = max(0, min(r0, rows))
    r1 = max(0, min(r1, rows))
    c0 = max(0, min(c0, cols))
    c1 = max(0, min(c1, cols))
    if r1 <= r0 or c1 <= c0:
        raise ValueError(f"无效裁剪窗口: {window}")

    new_bands = {name: arr[r0:r1, c0:c1].copy() for name, arr in rs_data.bands.items()}
    new_infos = {name: info for name, info in rs_data.infos.items() if name in new_bands}

    profile = rs_data.profile.copy()
    transform = profile.get('transform')
    if transform is not None:
        try:
            import rasterio
            new_transform = rasterio.Affine.translation(c0, r0) * transform
            profile['transform'] = new_transform
        except Exception:
            pass
    profile['height'] = r1 - r0
    profile['width'] = c1 - c0

    metadata = rs_data.metadata.copy()
    metadata['subset_window'] = window
    bandset = BandSet(bands=new_bands, infos=new_infos, profile=profile, metadata=metadata)
    new_rs = RemoteSensingData(bandset, source=rs_data.source + '_subset')
    new_rs.record_correction('subset_by_window', {'window': window})
    logger.info(f"按窗口裁剪完成: {window}")
    return new_rs


def subset_by_shapefile(rs_data, shapefile_path: Union[str, Path],
                        all_touched: bool = True) -> 'RemoteSensingData':
    """
    按 Shapefile/GeoJSON 的矢量范围裁剪 RemoteSensingData。
    返回矢量边界矩形内的数据，并将矩形外像元置为 nodata（NaN）。
    """
    from ..io.rs_data import RemoteSensingData, BandSet
    try:
        import rasterio
        from rasterio.features import geometry_mask
        import geopandas as gpd
    except ImportError as e:
        raise ImportError("需要 rasterio 和 geopandas") from e

    shapefile_path = Path(shapefile_path)
    if not shapefile_path.exists():
        raise FileNotFoundError(f"矢量文件不存在: {shapefile_path}")

    gdf = gpd.read_file(shapefile_path)
    if gdf.crs is None:
        logger.warning("矢量文件缺少 CRS，假设与栅格一致")
    elif rs_data.profile.get('crs') is not None and gdf.crs != rs_data.profile['crs']:
        gdf = gdf.to_crs(rs_data.profile['crs'])

    shapes = [geom.__geo_interface__ for geom in gdf.geometry if geom is not None]
    if not shapes:
        raise ValueError("矢量文件中没有有效几何")

    transform = rs_data.profile.get('transform')
    if transform is None:
        raise ValueError("栅格数据缺少 transform，无法做矢量裁剪")

    h, w = rs_data.shape
    mask = geometry_mask(shapes, transform=transform, invert=True, out_shape=(h, w),
                         all_touched=all_touched)

    new_bands = {}
    for name, arr in rs_data.bands.items():
        clipped = arr.copy().astype(np.float32)
        clipped[~mask] = np.nan
        new_bands[name] = clipped

    bandset = BandSet(bands=new_bands, infos=rs_data.infos.copy(),
                      profile=rs_data.profile.copy(), metadata=rs_data.metadata.copy())
    new_rs = RemoteSensingData(bandset, source=rs_data.source + '_clipped')
    new_rs.record_correction('subset_by_shapefile', {'shapefile': str(shapefile_path)})
    logger.info(f"按矢量裁剪完成: {shapefile_path}")
    return new_rs
