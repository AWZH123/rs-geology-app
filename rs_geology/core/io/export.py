# -*- coding: utf-8 -*-
"""
规范产物导出（GeoTIFF / Shapefile / Excel）统一封装
====================================================
为综合信息成矿预测的标准产物提供一致、可靠的导出入口，
便于在 ArcGIS / QGIS / Excel 等第三方软件中复用以支撑课题任务：

- GeoTIFF：有利度图、三位一体图等栅格产物（保留 CRS 与地理变换，ArcGIS 可直接打开）
- Shapefile：找矿靶区、线性构造等矢量产物（ESRI Shapefile）
- Excel：验证指标、靶区排序表等表格产物（.xlsx，含多工作表）

所有函数均为纯函数，不依赖 GUI，可被工作流、命令行、向导与 GUI 复用。
"""

from typing import Dict, List, Optional, Union

import numpy as np
import pandas as pd
from pathlib import Path


# --------------------------------------------------------------------- 网格归一化
def _normalize_grid(grid):
    """
    接受 UnifiedGrid 或 rasterio Profile/dict，返回 (transform, crs, height, width)。
    UnifiedGrid 约定：提供 transform() / crs / shape；
    rasterio Profile 约定：提供 transform / crs / height / width。
    """
    # UnifiedGrid（含 .transform() 可调用）
    transform = getattr(grid, 'transform', None)
    if callable(transform):
        try:
            t = transform()
            crs = getattr(grid, 'crs', None)
            shape = getattr(grid, 'shape', None)
            if t is not None and shape is not None:
                return t, crs, int(shape[0]), int(shape[1])
        except Exception:
            pass
    # 类 dict / mapping 对象（rasterio Profile 不是 dict 子类，故用鸭子类型）
    getter = getattr(grid, 'get', None)
    if callable(getter):
        t = getter('transform')
        if t is not None:
            crs = getter('crs')
            h = getter('height')
            w = getter('width')
            if h and w:
                return t, crs, int(h), int(w)
    raise ValueError(
        "无法从 grid 解析 transform/crs/shape，请传入 UnifiedGrid 或 rasterio Profile")


def _crs_from_grid(grid):
    if grid is None:
        return None
    # UnifiedGrid：.crs 属性
    crs = getattr(grid, 'crs', None)
    # 类 dict / mapping（dict 或 rasterio Profile）：.get('crs')
    getter = getattr(grid, 'get', None)
    if callable(getter) and crs is None:
        crs = getter('crs')
    return crs


# --------------------------------------------------------------------- GeoTIFF
def export_raster_as_geotiff(arr: np.ndarray, grid, path: Union[str, Path],
                             dtype=None, nodata=None, compress: str = 'lzw',
                             band_name: Optional[str] = None) -> str:
    """
    导出二维数组为 GeoTIFF（保留 CRS 与地理变换，ArcGIS / QGIS 可直接打开）。

    arr    : 2D numpy 数组 (H, W)
    grid   : UnifiedGrid 或 rasterio Profile/dict，提供地理参考
    path   : 输出路径（.tif）
    dtype  : 输出数据类型（默认沿用 arr.dtype）
    nodata : nodata 值（默认 None）
    compress: 压缩方式（默认 lzw）
    band_name: 波段描述名
    返回输出文件路径字符串。
    """
    import rasterio
    arr = np.asarray(arr)
    if arr.ndim != 2:
        raise ValueError(f"GeoTIFF 导出仅支持 2D 数组，收到 {arr.ndim}D")
    transform, crs, height, width = _normalize_grid(grid)
    if dtype is None:
        dtype = arr.dtype
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    profile = {
        'driver': 'GTiff',
        'height': height,
        'width': width,
        'count': 1,
        'dtype': np.dtype(dtype).name,
        'crs': crs,
        'transform': transform,
        'compress': compress,
    }
    if nodata is not None:
        profile['nodata'] = float(nodata)
    with rasterio.open(path, 'w', **profile) as ds:
        ds.write(arr.astype(dtype), 1)
        if band_name:
            try:
                ds.set_band_description(1, str(band_name))
            except Exception:
                pass
            ds.update_tags(name=str(band_name))
    return str(path)


# --------------------------------------------------------------------- Shapefile
def export_geodataframe_as_shapefile(gdf, path: Union[str, Path]) -> str:
    """导出 GeoDataFrame 为 ESRI Shapefile（自动补 .shp 后缀）。"""
    import geopandas as gpd
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() != '.shp':
        path = path.with_suffix('.shp')
    if not isinstance(gdf, gpd.GeoDataFrame):
        gdf = gpd.GeoDataFrame(gdf)
    gdf.to_file(str(path), driver='ESRI Shapefile')
    return str(path)


# --------------------------------------------------------------------- Excel
def export_table_as_excel(tables, path: Union[str, Path],
                          default_sheet: str = '数据') -> str:
    """
    导出表格为 Excel (.xlsx)。

    tables: 单个 pd.DataFrame，或 {工作表名: DataFrame / list[dict] / dict}
    返回输出文件路径字符串。
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() != '.xlsx':
        path = path.with_suffix('.xlsx')

    if isinstance(tables, pd.DataFrame):
        frames = {default_sheet: tables}
    elif isinstance(tables, dict):
        frames = {}
        for k, v in tables.items():
            if isinstance(v, pd.DataFrame):
                frames[k] = v
            elif isinstance(v, (list, dict)):
                frames[k] = pd.DataFrame(v)
            else:
                raise TypeError(f"工作表 {k} 无法转为 DataFrame：{type(v)}")
    else:
        raise TypeError("tables 应为 DataFrame 或 {表名: DataFrame}")

    if not frames:
        raise ValueError("没有可导出的表格数据")

    with pd.ExcelWriter(path, engine='openpyxl') as writer:
        for sheet, df in frames.items():
            df.to_excel(writer, sheet_name=str(sheet)[:31], index=False)
    return str(path)


def export_targets_as_excel(targets: Union[list, pd.DataFrame],
                            path: Union[str, Path],
                            default_sheet: str = '找矿靶区') -> str:
    """把靶区列表（list[dict] 或 DataFrame）导出为 Excel。"""
    if isinstance(targets, pd.DataFrame):
        df = targets
    else:
        df = pd.DataFrame(targets)
    return export_table_as_excel(df, path, default_sheet=default_sheet)


# --------------------------------------------------------------------- 一键产物包
def export_prediction_package(prospectivity=None, trinity_map=None, grid=None,
                              targets=None, validation: Optional[dict] = None,
                              out_dir: Union[str, Path] = '.') -> Dict[str, str]:
    """
    一键导出综合预测规范产物：

    - prospectivity.tif      有利度图 GeoTIFF（ArcGIS 可用）
    - trinity_map.tif        三位一体综合有利度图 GeoTIFF
    - targets.shp            找矿靶区 Shapefile（以靶区中心 cx/cy 为点）
    - prediction_stats.xlsx  验证指标 + 靶区排序表

    缺失的输入对应产物将被跳过。返回 {产物名: 路径}。
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, str] = {}

    if prospectivity is not None and grid is not None:
        paths['prospectivity_tif'] = export_raster_as_geotiff(
            prospectivity, grid, out_dir / 'prospectivity.tif',
            dtype='float32', nodata=-9999, band_name='prospectivity')

    if trinity_map is not None and grid is not None:
        paths['trinity_tif'] = export_raster_as_geotiff(
            trinity_map, grid, out_dir / 'trinity_map.tif',
            dtype='float32', nodata=-9999, band_name='trinity')

    if targets:
        df = targets if isinstance(targets, pd.DataFrame) else pd.DataFrame(targets)
        gdf = None
        if {'cx', 'cy'}.issubset(df.columns):
            try:
                from geopandas import GeoDataFrame
                from shapely.geometry import Point
                crs = _crs_from_grid(grid)
                gdf = GeoDataFrame(
                    df,
                    geometry=[Point(x, y) for x, y in zip(df['cx'], df['cy'])],
                    crs=crs)
            except Exception:
                gdf = None
        if gdf is not None:
            paths['targets_shp'] = export_geodataframe_as_shapefile(
                gdf, out_dir / 'targets.shp')
        # 同时保留一份 Excel 便于统计
        paths['targets_xlsx'] = export_targets_as_excel(df, out_dir / 'targets.xlsx')

    tables: Dict[str, pd.DataFrame] = {}
    if validation:
        vkeys = ['roc_auc', 'success_rate_auc', 'area_50', 'area_90',
                 'spatial_cv_mean', 'random_cv_mean', 'leakage_ratio']
        rows = {k: [validation[k]] for k in vkeys if k in validation}
        if rows:
            tables['验证指标'] = pd.DataFrame(rows).T.rename(columns={0: '值'})
    if targets:
        tables['找矿靶区'] = (targets if isinstance(targets, pd.DataFrame)
                              else pd.DataFrame(targets))
    if tables:
        paths['stats_xlsx'] = export_table_as_excel(
            tables, out_dir / 'prediction_stats.xlsx')

    return paths
