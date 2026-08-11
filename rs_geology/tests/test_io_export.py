# -*- coding: utf-8 -*-
"""规范产物导出测试：GeoTIFF / Shapefile / Excel  reopen 校验 + 一键产物包。"""
import numpy as np
import pytest
from rasterio.transform import from_origin
from shapely.geometry import Point

from rs_geology.core.io.export import (
    export_raster_as_geotiff, export_geodataframe_as_shapefile,
    export_table_as_excel, export_targets_as_excel,
)


class FakeGrid:
    """模拟 UnifiedGrid（提供 transform()/crs/shape）。"""
    def __init__(self, transform, crs, shape):
        self._t, self._c, self._s = transform, crs, shape

    def transform(self):
        return self._t

    @property
    def crs(self):
        return self._c

    @property
    def shape(self):
        return self._s


@pytest.fixture
def profile_grid():
    transform = from_origin(100.0, 40.0, 30.0, 30.0)
    return {'transform': transform, 'crs': 'EPSG:4326', 'height': 20, 'width': 20}


@pytest.fixture
def unified_grid():
    transform = from_origin(100.0, 40.0, 30.0, 30.0)
    return FakeGrid(transform, 'EPSG:4326', (20, 20))


# ---------------------------------------------------------------- GeoTIFF
def test_export_raster_geotiff_dict_grid(profile_grid, tmp_path):
    arr = np.random.rand(20, 20).astype('float32')
    p = tmp_path / 'out.tif'
    export_path = export_raster_as_geotiff(arr, profile_grid, p,
                                           dtype='float32', nodata=-9999)
    import rasterio
    with rasterio.open(export_path) as ds:
        assert ds.count == 1
        assert ds.height == 20 and ds.width == 20
        assert ds.crs.to_epsg() == 4326
        assert ds.nodata == -9999
        data = ds.read(1)
        assert data.shape == (20, 20)


def test_export_raster_geotiff_unified_grid(unified_grid, tmp_path):
    arr = np.arange(400, dtype='float32').reshape(20, 20)
    p = tmp_path / 'u.tif'
    export_raster_as_geotiff(arr, unified_grid, p, band_name='prospectivity')
    import rasterio
    with rasterio.open(p) as ds:
        assert ds.read(1).shape == (20, 20)
        assert ds.crs.to_epsg() == 4326


# ---------------------------------------------------------------- Shapefile
def test_export_geodataframe_shapefile(tmp_path):
    import geopandas as gpd
    gdf = gpd.GeoDataFrame(
        {'id': [1, 2], 'prob': [0.9, 0.8]},
        geometry=[Point(100.0, 40.0), Point(100.1, 40.1)], crs='EPSG:4326')
    p = tmp_path / 'pts.shp'
    out = export_geodataframe_as_shapefile(gdf, p)
    assert str(out).endswith('.shp')
    re = gpd.read_file(out)
    assert len(re) == 2
    assert re.crs.to_epsg() == 4326


# ---------------------------------------------------------------- Excel
def test_export_table_as_excel_single_df(tmp_path):
    import pandas as pd
    df = pd.DataFrame({'a': [1, 2], 'b': [3, 4]})
    p = tmp_path / 'single.xlsx'
    export_table_as_excel(df, p)
    back = pd.read_excel(p)
    assert list(back.columns) == ['a', 'b']
    assert len(back) == 2


def test_export_table_as_excel_multi_sheet(tmp_path):
    import pandas as pd
    tables = {
        '验证指标': pd.DataFrame({'roc_auc': [0.85]}),
        '找矿靶区': pd.DataFrame({'rank': [1], 'mean_prob': [0.9]}),
    }
    p = tmp_path / 'multi.xlsx'
    export_table_as_excel(tables, p)
    back = pd.read_excel(p, sheet_name=None)
    assert set(back.keys()) == {'验证指标', '找矿靶区'}


def test_export_targets_as_excel(tmp_path):
    targets = [{'rank': 1, 'cx': 100.0, 'cy': 40.0, 'mean_prob': 0.9},
               {'rank': 2, 'cx': 100.1, 'cy': 40.1, 'mean_prob': 0.8}]
    p = tmp_path / 'targets.xlsx'
    export_targets_as_excel(targets, p)
    import pandas as pd
    back = pd.read_excel(p)
    assert len(back) == 2


# ---------------------------------------------------------------- 一键产物包
def test_export_prediction_package(unified_grid, tmp_path):
    import geopandas as gpd
    from rs_geology.core.io.export import export_prediction_package

    prospectivity = np.random.rand(20, 20).astype('float32')
    trinity_map = np.random.rand(20, 20).astype('float32')
    targets = [{'rank': 1, 'cx': 100.0, 'cy': 40.0, 'mean_prob': 0.9,
                'max_prob': 0.95, 'area_km2': 1.2},
               {'rank': 2, 'cx': 100.3, 'cy': 40.3, 'mean_prob': 0.8,
                'max_prob': 0.88, 'area_km2': 0.9}]
    validation = {'roc_auc': 0.86, 'success_rate_auc': 0.84, 'area_50': 0.3, 'area_90': 0.6}

    paths = export_prediction_package(
        prospectivity=prospectivity, trinity_map=trinity_map, grid=unified_grid,
        targets=targets, validation=validation, out_dir=tmp_path)

    # tif
    import rasterio
    assert 'prospectivity_tif' in paths
    assert 'trinity_tif' in paths
    with rasterio.open(paths['prospectivity_tif']) as ds:
        assert ds.read(1).shape == (20, 20)
    # shp
    assert 'targets_shp' in paths
    re = gpd.read_file(paths['targets_shp'])
    assert len(re) == 2
    # xlsx
    assert 'stats_xlsx' in paths
    import pandas as pd
    back = pd.read_excel(paths['stats_xlsx'], sheet_name=None)
    assert '验证指标' in back and '找矿靶区' in back


def test_export_prediction_package_missing_grid_skips_raster(unified_grid, tmp_path):
    from rs_geology.core.io.export import export_prediction_package
    targets = [{'rank': 1, 'cx': 100.0, 'cy': 40.0, 'mean_prob': 0.9}]
    paths = export_prediction_package(targets=targets, grid=None, out_dir=tmp_path)
    # 无网格 -> 无 tif；但靶区 Excel 仍应生成
    assert 'prospectivity_tif' not in paths
    assert 'targets_xlsx' in paths
