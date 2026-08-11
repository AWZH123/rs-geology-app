# -*- coding: utf-8 -*-
"""
规范成图 GeoTIFF 落盘链路端到端验证（headless / offscreen）。

覆盖：
1. save_layer_as_geotiff 核心：写盘后读回，shape / CRS / 地理变换 / 数值 往返一致。
2. CartographyDialog._save_tif 接线：mock 主窗口（evidence_grid + last_prospectivity）
   + 打桩 QFileDialog / QMessageBox，触发导出后文件可被 rasterio 正确打开。

不依赖真实 GUI 事件循环；沿用线程限制以免 OOM。
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('VECLIB_MAXIMUM_THREADS', '1')

import numpy as np
import pytest
import matplotlib
matplotlib.use('Agg')
from PyQt5.QtWidgets import QApplication, QFileDialog, QMessageBox

from rs_geology.core.evidence import UnifiedGrid, save_layer_as_geotiff
from rs_geology.gui.widgets.cartography_dialog import CartographyDialog


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication(sys.argv)


def test_save_layer_as_geotiff_roundtrip():
    grid = UnifiedGrid.from_bounds((0.0, 0.0, 1.0, 1.0), 0.01, 'EPSG:4326')
    rng = np.random.default_rng(0)
    arr = rng.random(grid.shape).astype(np.float32)
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, 'layer.tif')
        save_layer_as_geotiff(arr, grid, path)
        import rasterio
        with rasterio.open(path) as ds:
            assert ds.height == grid.shape[0] and ds.width == grid.shape[1]
            assert ds.count == 1
            assert ds.crs.to_string() == 'EPSG:4326'
            tr = grid.transform()
            assert ds.transform.a == pytest.approx(tr.a)
            assert ds.transform.e == pytest.approx(tr.e)
            assert ds.transform.c == pytest.approx(tr.c)
            assert ds.transform.f == pytest.approx(tr.f)
            back = ds.read(1)
            assert np.allclose(back, arr)


def test_save_layer_as_geotiff_projected_crs():
    grid = UnifiedGrid.from_bounds((400000.0, 3000000.0, 400100.0, 3000100.0),
                                    10.0, 'EPSG:32650')
    rng = np.random.default_rng(1)
    arr = rng.random(grid.shape).astype(np.float32)
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, 'layer_proj.tif')
        save_layer_as_geotiff(arr, grid, path)
        import rasterio
        with rasterio.open(path) as ds:
            assert ds.crs.to_string() == 'EPSG:32650'
            tr = grid.transform()
            assert ds.transform.a == pytest.approx(tr.a)
            assert ds.transform.f == pytest.approx(tr.f)
            assert np.allclose(ds.read(1), arr)


class _LayerTree:
    def __init__(self):
        self._layers = {}


class MockMainWindow:
    def __init__(self):
        self.layer_tree = _LayerTree()
        self.evidence_grid = UnifiedGrid.from_bounds((0.0, 0.0, 1.0, 1.0), 0.01, 'EPSG:4326')
        rng = np.random.default_rng(2)
        arr = rng.random(self.evidence_grid.shape).astype(np.float32)
        self.last_prospectivity = (arr, '成矿有利度图', '随机森林')
        self.deposit_points = None


@pytest.fixture(autouse=True)
def patch_dialogs(monkeypatch):
    monkeypatch.setattr(QMessageBox, 'information', lambda *a, **k: QMessageBox.Ok)
    monkeypatch.setattr(QMessageBox, 'warning', lambda *a, **k: QMessageBox.Ok)
    monkeypatch.setattr(QMessageBox, 'critical', lambda *a, **k: QMessageBox.Ok)


def test_cartography_dialog_save_tif(app, monkeypatch):
    mw = MockMainWindow()
    dlg = CartographyDialog(mw)
    dlg.combo_type.setCurrentText('成矿有利度图')
    expected = mw.last_prospectivity[0]
    with tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, 'prospectivity.tif')
        monkeypatch.setattr(QFileDialog, 'getSaveFileName',
                            lambda *a, **k: (out, 'GeoTIFF (*.tif)'))
        dlg._save_tif()
        # 文件已写出且可被 rasterio 正确打开
        import rasterio
        assert os.path.exists(out)
        with rasterio.open(out) as ds:
            assert ds.height == expected.shape[0] and ds.width == expected.shape[1]
            assert ds.crs.to_string() == 'EPSG:4326'
            assert np.allclose(ds.read(1), expected)
