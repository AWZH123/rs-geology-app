# -*- coding: utf-8 -*-
"""
GIS 叠置分析（课题/论文锦上添花）

提供矢量叠置与空间连接，支撑：
  - 地质体专属性（成矿有利区与各地质单元的交集面积/比例）
  - 岩性–矿化关系（矿点落入各地层/岩体的数量与占比）
基于 geopandas 的 intersect / union / clip 与空间连接。
"""

from typing import Dict, List, Optional, Sequence

try:
    import geopandas as gpd
    from shapely.geometry import Polygon, Point
    _HAS_GPD = True
except Exception:  # pragma: no cover
    _HAS_GPD = False

import numpy as np

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    _HAS_MPL = True
except Exception:  # pragma: no cover
    _HAS_MPL = False


def _require():
    if not _HAS_GPD:
        raise ImportError("GIS 叠置分析需要 geopandas: pip install geopandas")


def overlay(gdf_a, gdf_b, how: str = 'intersection'):
    """对两个 GeoDataFrame 做叠置（intersection/union/difference/identity）。"""
    _require()
    a = gdf_a if hasattr(gdf_a, 'geometry') else gpd.GeoDataFrame(gdf_a)
    b = gdf_b if hasattr(gdf_b, 'geometry') else gpd.GeoDataFrame(gdf_b)
    return a.overlay(b, how=how)


def clip(gdf, clip_gdf):
    """用 clip_gdf 裁剪 gdf（保留落入裁剪范围内的要素）。"""
    _require()
    return gdf.clip(clip_gdf)


def point_unit_join(points_gdf, unit_gdf, unit_col: str = 'unit'):
    """
    把点（如矿点）空间连接到面（地质单元），返回带单元属性的点层。
    points_gdf / unit_gdf 为 GeoDataFrame；unit_col 为单元名/编号列。
    """
    _require()
    joined = gpd.sjoin(points_gdf, unit_gdf[['geometry', unit_col]],
                       how='left', predicate='within')
    return joined


def exclusivity_table(unit_gdf, points_gdf, unit_col: str = 'unit',
                      value_col: Optional[str] = None) -> Dict:
    """
    地质体专属性表：每个地质单元内的矿点数量、占比、均值（若提供 value_col）。

    返回 dict：{unit: {'count', 'proportion', 'mean_value', 'area'}}。
    """
    _require()
    joined = point_unit_join(points_gdf, unit_gdf, unit_col=unit_col)
    total = len(joined)
    result = {}
    for unit, grp in joined.groupby(unit_col):
        rec = {
            'count': int(len(grp)),
            'proportion': float(len(grp) / total) if total else 0.0,
        }
        if value_col and value_col in grp.columns:
            vals = grp[value_col].dropna()
            rec['mean_value'] = float(np.nanmean(vals)) if len(vals) else float('nan')
        # 单元面积（投影坐标下为面积，地理坐标下为近似）
        urow = unit_gdf[unit_gdf[unit_col] == unit]
        if len(urow):
            rec['area'] = float(urow.geometry.area.iloc[0])
        result[str(unit)] = rec
    return result


def lithology_mineral_relation(unit_gdf, mineral_gdf, unit_col: str = 'unit',
                               mineral_col: Optional[str] = None) -> Dict:
    """
    岩性–矿化关系：矿点（mineral_gdf）落入各地层/岩体（unit_gdf）的数量与占比，
    以及按 mineral_col 分类的明细（若提供）。本质是专属性分析的一种表述。
    """
    _require()
    base = exclusivity_table(unit_gdf, mineral_gdf, unit_col=unit_col)
    if mineral_col and mineral_col in mineral_gdf.columns:
        joined = point_unit_join(mineral_gdf, unit_gdf, unit_col=unit_col)
        for unit in base.keys():
            sub = joined[joined[unit_col] == unit]
            counts = sub[mineral_col].value_counts().to_dict()
            base[unit]['mineral_type_counts'] = {str(k): int(v) for k, v in counts.items()}
    return base


def plot_overlay(gdf, column: Optional[str] = None, title: str = 'GIS 叠置结果',
                 cmap: str = 'tab20'):
    """绘制叠置结果的 matplotlib Figure。"""
    if not _HAS_MPL:
        return None
    from ...core.ml.evaluation import _set_chinese_font
    _set_chinese_font()
    fig, ax = plt.subplots(figsize=(6, 5))
    if column and column in gdf.columns:
        gdf.plot(column=column, ax=ax, cmap=cmap, legend=True)
    else:
        gdf.plot(ax=ax, cmap=cmap)
    ax.set_title(title)
    ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout()
    return fig
