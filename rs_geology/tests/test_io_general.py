# -*- coding: utf-8 -*-
"""数据接入通用性测试（批次①）：化探表识别、矢量读取、统一分派。"""

import numpy as np
import pandas as pd
import pytest

gpd = pytest.importorskip('geopandas')
rasterio = pytest.importorskip('rasterio')

from rs_geology.core.io.geochem_io import (
    load_geochem_table, detect_coordinate_columns, detect_value_columns,
    table_to_points_gdf)
from rs_geology.core.io.vector_io import read_vector, vector_to_mask_grid
from rs_geology.core.io.loaders import load_dataset, describe_dataset
from rs_geology.core.io.errors import DataLoadError


def _make_geochem_df(n=20, seed=0):
    rng = np.random.default_rng(seed)
    xs = np.round(rng.uniform(100.0, 101.0, n), 5)
    ys = np.round(rng.uniform(29.0, 30.0, n), 5)
    return pd.DataFrame({
        'sample_id': [f'S{i:03d}' for i in range(n)],
        'x': xs, 'y': ys,
        'Au': rng.exponential(0.5, n),
        'Cu': rng.normal(30, 10, n),
        'SiO2': rng.normal(60, 5, n),
    })


def test_detect_coordinate_and_value_columns():
    df = _make_geochem_df()
    x_col, y_col = detect_coordinate_columns(df)
    assert (x_col, y_col) == ('x', 'y')
    vals = detect_value_columns(df, x_col, y_col)
    # sample_id 是非数值字符串，应被排除；Au/Cu/SiO2 数值应保留
    assert set(vals) == {'Au', 'Cu', 'SiO2'}


def test_load_geochem_csv_autodetect(tmp_path):
    df = _make_geochem_df()
    p = tmp_path / 'geochem.csv'
    df.to_csv(p, index=False, encoding='utf-8-sig')
    out, x_col, y_col, vals = load_geochem_table(p)
    assert x_col == 'x' and y_col == 'y'
    assert set(vals) == {'Au', 'Cu', 'SiO2'}
    assert len(out) == 20


def test_load_geochem_csv_gbk(tmp_path):
    df = _make_geochem_df()
    p = tmp_path / 'geochem_gbk.csv'
    # 用中文列名 + gbk 编码
    df2 = df.rename(columns={'x': '经度', 'y': '纬度'})
    df2.to_csv(p, index=False, encoding='gbk')
    out, x_col, y_col, vals = load_geochem_table(p)
    assert x_col == '经度' and y_col == '纬度'
    assert set(vals) == {'Au', 'Cu', 'SiO2'}


def test_load_geochem_excel_multisheet(tmp_path):
    df = _make_geochem_df()
    p = tmp_path / 'geochem.xlsx'
    with pd.ExcelWriter(p) as w:
        df.to_excel(w, sheet_name='数据', index=False)
        df.head(3).to_excel(w, sheet_name='摘要', index=False)
    out, x_col, y_col, vals = load_geochem_table(p)
    assert x_col == 'x' and y_col == 'y'
    assert len(out) == 20


def test_table_to_points_gdf(tmp_path):
    df = _make_geochem_df()
    gdf = table_to_points_gdf(df, 'x', 'y', value_cols=['Au', 'Cu'])
    assert len(gdf) == 20
    assert gdf.crs is None
    assert 'Au' in gdf.columns


def test_read_vector_and_mask(tmp_path):
    # 构造一个多边形 GeoDataFrame
    from shapely.geometry import Polygon
    poly = Polygon([(100.1, 29.1), (100.5, 29.1), (100.5, 29.5), (100.1, 29.5)])
    gdf = gpd.GeoDataFrame({'id': [1]}, geometry=[poly], crs='EPSG:4326')
    p = tmp_path / 'unit.geojson'
    gdf.to_file(p, driver='GeoJSON')

    gdf2 = read_vector(p)
    assert len(gdf2) == 1

    from rasterio.transform import from_origin
    transform = from_origin(100.0, 30.0, 0.1, 0.1)
    mask = vector_to_mask_grid(gdf2, (10, 10), transform, value=1)
    assert mask.shape == (10, 10)
    assert mask.sum() > 0  # 多边形覆盖部分像元


def test_load_dataset_dispatch_raster(tmp_path):
    # 写一个简单 tif
    from rasterio.transform import from_origin
    arr = np.random.default_rng(1).random((1, 12, 12)).astype(np.float32)
    profile = {
        'driver': 'GTiff', 'height': 12, 'width': 12, 'count': 1,
        'dtype': 'float32', 'crs': 'EPSG:4326',
        'transform': from_origin(100.0, 30.0, 30.0, 30.0),
    }
    p = tmp_path / 'r.tif'
    with rasterio.open(p, 'w', **profile) as dst:
        dst.write(arr)
    data, kind, meta = load_dataset(p)
    assert kind == 'raster'
    assert len(meta['bands']) >= 1


def test_load_dataset_dispatch_table(tmp_path):
    df = _make_geochem_df()
    p = tmp_path / 'g.csv'
    df.to_csv(p, index=False, encoding='utf-8-sig')
    data, kind, meta = load_dataset(p)
    assert kind == 'table'
    assert meta['x_col'] == 'x'
    assert meta['y_col'] == 'y'


def test_load_dataset_dispatch_vector(tmp_path):
    from shapely.geometry import Point
    gdf = gpd.GeoDataFrame({'v': [1, 2]}, geometry=[Point(100.1, 29.1), Point(100.2, 29.2)],
                           crs='EPSG:4326')
    p = tmp_path / 'pts.geojson'
    gdf.to_file(p, driver='GeoJSON')
    data, kind, meta = load_dataset(p)
    assert kind == 'vector'
    assert meta['rows'] == 2


def test_load_dataset_missing_path(tmp_path):
    with pytest.raises(DataLoadError):
        load_dataset(tmp_path / 'not_exist.csv')


def test_describe_dataset_failure(tmp_path):
    txt = describe_dataset(tmp_path / 'missing.tif')
    assert '加载失败' in txt
