# -*- coding: utf-8 -*-
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import numpy as np
import pandas as pd
import pytest

from rs_geology.core.io.csv_io import load_csv, save_csv
from rs_geology.core.io.vector_io import write_points_shapefile, write_points_geojson
from rs_geology.core.io.rs_data import RemoteSensingData

try:
    import geopandas  # noqa: F401
    HAS_GEOPANDAS = True
except ImportError:
    HAS_GEOPANDAS = False


@pytest.fixture
def sample_csv(tmp_path):
    path = tmp_path / "sample.csv"
    df = pd.DataFrame({
        'x': [1.0, 2.0, 3.0],
        'y': [4.0, 5.0, 6.0],
        'Cu': [0.1, 0.2, 0.3],
    })
    df.to_csv(path, index=False)
    return path


def test_load_csv(sample_csv):
    df = load_csv(str(sample_csv))
    assert len(df) == 3
    assert list(df.columns) == ['x', 'y', 'Cu']


def test_save_csv(tmp_path):
    df = pd.DataFrame({'a': [1, 2], 'b': [3, 4]})
    path = tmp_path / "out.csv"
    save_csv(df, str(path))
    loaded = pd.read_csv(path)
    assert loaded.equals(df)


@pytest.mark.skipif(not HAS_GEOPANDAS, reason="需要安装 geopandas")
def test_write_points_geojson(tmp_path):
    path = tmp_path / "points.geojson"
    df = pd.DataFrame({
        'x': [100.0, 101.0],
        'y': [30.0, 31.0],
        'name': ['A', 'B'],
    })
    write_points_geojson(df, str(path), x_col='x', y_col='y')
    assert path.exists()


@pytest.mark.skipif(not HAS_GEOPANDAS, reason="需要安装 geopandas")
def test_write_points_shapefile(tmp_path):
    path = tmp_path / "points.shp"
    df = pd.DataFrame({
        'x': [100.0, 101.0],
        'y': [30.0, 31.0],
        'name': ['A', 'B'],
    })
    write_points_shapefile(df, str(path), x_col='x', y_col='y')
    assert path.exists()


def test_remote_sensing_data_profile(rs=None):
    rs = RemoteSensingData.from_simulated(size=32)
    profile = rs.build_profile(count=1, dtype=np.float32)
    assert profile['driver'] == 'GTiff'
    assert profile['height'] == 32
    assert profile['width'] == 32


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
