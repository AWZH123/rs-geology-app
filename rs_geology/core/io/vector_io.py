# -*- coding: utf-8 -*-
"""
矢量导出工具：将栅格分割结果、线性构造等导出为 Shapefile/GeoJSON。
"""

import numpy as np
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

logger = logging.getLogger('rs_geology')


def raster_to_shapes(data: np.ndarray, transform, mask_value=None, connectivity: int = 4):
    """将二值/分类栅格转为 geojson-like 几何字典。"""
    try:
        import rasterio.features
        import shapely.geometry as geom
    except ImportError:
        raise ImportError("需要安装 rasterio 和 shapely: pip install rasterio shapely")

    if mask_value is not None:
        mask = (data == mask_value)
    else:
        mask = (data > 0)

    shapes = rasterio.features.shapes(data.astype(np.int32), mask=mask, transform=transform, connectivity=connectivity)
    results = []
    for geom_dict, val in shapes:
        g = geom.shape(geom_dict)
        results.append({'geometry': g, 'properties': {'value': int(val)}})
    return results


def lineaments_to_shapes(lines: List[Tuple[Tuple[float, float], Tuple[float, float]]],
                         transform=None) -> List[Dict]:
    """将线段列表转为 geojson-like 几何字典。"""
    try:
        import shapely.geometry as geom
    except ImportError:
        raise ImportError("需要安装 shapely: pip install shapely")

    results = []
    for (r1, c1), (r2, c2) in lines:
        if transform is not None:
            x1, y1 = transform * (c1, r1)
            x2, y2 = transform * (c2, r2)
        else:
            x1, y1, x2, y2 = c1, r1, c2, r2
        line = geom.LineString([(x1, y1), (x2, y2)])
        results.append({'geometry': line, 'properties': {'length': line.length}})
    return results


def export_shapes_to_file(features: List[Dict], output_path: Union[str, Path], crs=None):
    """将几何字典列表导出为 Shapefile 或 GeoJSON。"""
    try:
        import geopandas as gpd
    except ImportError:
        raise ImportError("需要安装 geopandas: pip install geopandas")

    output_path = Path(output_path)
    gdf = gpd.GeoDataFrame.from_features(features, crs=crs)
    if output_path.suffix.lower() == '.geojson':
        gdf.to_file(output_path, driver='GeoJSON')
    else:
        gdf.to_file(output_path)
    logger.info(f"导出矢量: {output_path}")
    return str(output_path)


def df_to_points(df, x_col: str = 'x', y_col: str = 'y', crs=None):
    """将含 x/y 列的 DataFrame 转为 GeoDataFrame。"""
    try:
        import geopandas as gpd
        import shapely.geometry as geom
    except ImportError:
        raise ImportError("需要安装 geopandas 和 shapely: pip install geopandas shapely")

    geometry = [geom.Point(xy) for xy in zip(df[x_col], df[y_col])]
    gdf = gpd.GeoDataFrame(df.copy(), geometry=geometry, crs=crs)
    return gdf


def write_points_geojson(df, output_path: Union[str, Path],
                         x_col: str = 'x', y_col: str = 'y', crs=None):
    """将 DataFrame 点数据保存为 GeoJSON。"""
    gdf = df_to_points(df, x_col=x_col, y_col=y_col, crs=crs)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_file(output_path, driver='GeoJSON')
    return str(output_path)


def write_points_shapefile(df, output_path: Union[str, Path],
                           x_col: str = 'x', y_col: str = 'y', crs=None):
    """将 DataFrame 点数据保存为 Shapefile。"""
    gdf = df_to_points(df, x_col=x_col, y_col=y_col, crs=crs)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_file(output_path)
    return str(output_path)
