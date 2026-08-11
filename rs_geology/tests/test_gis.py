# -*- coding: utf-8 -*-
import os
import matplotlib
matplotlib.use('Agg')
import numpy as np
import pytest

geopandas = pytest.importorskip('geopandas')
from shapely.geometry import Polygon, Point
import geopandas as gpd

from rs_geology.core.gis.overlay import (
    overlay, clip, exclusivity_table, lithology_mineral_relation, point_unit_join, plot_overlay,
)


def _units():
    # 两个相邻方形地质单元
    gdf = gpd.GeoDataFrame({
        'unit': ['A', 'B'],
        'geometry': [
            Polygon([(0, 0), (5, 0), (5, 5), (0, 5)]),
            Polygon([(5, 0), (10, 0), (10, 5), (5, 5)]),
        ],
    })
    return gdf


def _minerals():
    pts = [(2, 2), (3, 4), (7, 1), (9, 4), (6, 2)]
    gdf = gpd.GeoDataFrame({
        'id': list(range(len(pts))),
        'val': [0.8, 0.3, 0.9, 0.5, 0.6],
        'geometry': [Point(x, y) for x, y in pts],
    })
    return gdf


def test_overlay_intersection():
    a = _units()
    b = gpd.GeoDataFrame({'geometry': [Polygon([(4, 0), (7, 0), (7, 5), (4, 5)])]})
    res = overlay(a, b, how='intersection')
    assert len(res) == 2  # 与两个单元都有交
    assert (res.area > 0).all()


def test_clip():
    a = _units()
    b = gpd.GeoDataFrame({'geometry': [Polygon([(-1, -1), (6, -1), (6, 6), (-1, 6)])]})
    res = clip(a, b)
    assert len(res) == 2
    # 单元 A 被裁剪到 x<=6 范围内
    assert res.iloc[0].geometry.area <= 25.0 + 1e-6


def test_exclusivity_table():
    units = _units()
    mins = _minerals()
    tab = exclusivity_table(units, mins, unit_col='unit', value_col='val')
    assert set(tab.keys()) == {'A', 'B'}
    # 单元 A 含 2 个点，B 含 3 个点
    assert tab['A']['count'] == 2
    assert tab['B']['count'] == 3
    # 占比之和 ≈ 1
    assert abs(tab['A']['proportion'] + tab['B']['proportion'] - 1.0) < 1e-6
    # 单元 B 的均值
    assert abs(tab['B']['mean_value'] - (0.9 + 0.5 + 0.6) / 3) < 1e-6


def test_lithology_mineral_relation():
    units = _units()
    mins = _minerals()
    mins['type'] = ['Au', 'Au', 'Cu', 'Cu', 'Au']
    rel = lithology_mineral_relation(units, mins, unit_col='unit', mineral_col='type')
    assert 'mineral_type_counts' in rel['A']
    assert rel['A']['mineral_type_counts']['Au'] == 2


def test_point_unit_join():
    units = _units()
    mins = _minerals()
    joined = point_unit_join(mins, units, unit_col='unit')
    assert 'unit' in joined.columns
    assert set(joined['unit'].dropna().unique()) <= {'A', 'B'}


def test_plot_overlay_returns_figure():
    a = _units()
    b = gpd.GeoDataFrame({'geometry': [Polygon([(4, 0), (7, 0), (7, 5), (4, 5)])]})
    res = overlay(a, b, how='intersection')
    fig = plot_overlay(res, title='test')
    assert fig is not None
