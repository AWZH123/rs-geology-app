# -*- coding: utf-8 -*-
"""阶段四新增功能单元测试。"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import numpy as np
import pytest

from PyQt5.QtWidgets import QApplication
from rs_geology.gui.widgets.image_canvas import ImageCanvas
from rs_geology.core.sample_data import generate_sample_data_package


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication(sys.argv)


@pytest.fixture
def canvas(app):
    c = ImageCanvas()
    yield c
    c.close()


def test_layer_style_methods(canvas):
    data = np.random.rand(50, 60).astype(np.float32)
    canvas.display_index(data, title='test', cmap='jet')
    canvas.set_image_alpha(0.5)
    canvas.set_image_cmap('viridis')
    canvas.set_image_clim(0.1, 0.9)
    assert canvas.current_stretch()[2] == 'jet'  # cmap 记录保持


def test_swipe_compare(canvas):
    top = np.random.rand(50, 60).astype(np.float32)
    bottom = np.random.rand(50, 60).astype(np.float32)
    canvas.display_index(top, title='top', cmap='jet')
    canvas.start_swipe(bottom, orientation='vertical')
    assert canvas._swipe_active
    assert canvas._swipe_bottom is not None
    assert canvas._swipe_line is not None
    # 拖动分割线到 20
    canvas._update_swipe(20.0)
    alpha = canvas._im.get_alpha()
    assert alpha is not None
    assert alpha.shape == top.shape
    # 左侧（列 < 20）顶层可见，右侧底层可见
    assert alpha[:, 10].mean() > 0.9
    assert alpha[:, 50].mean() < 0.1
    canvas.stop_swipe()
    assert not canvas._swipe_active
    assert canvas._swipe_bottom is None
    assert canvas._swipe_line is None


def test_swipe_horizontal(canvas):
    top = np.random.rand(40, 40).astype(np.float32)
    bottom = np.random.rand(40, 40).astype(np.float32)
    canvas.display_index(top, title='top')
    canvas.start_swipe(bottom, orientation='horizontal')
    canvas._update_swipe(15.0)
    alpha = canvas._im.get_alpha()
    assert alpha.shape == top.shape
    assert alpha[5, :].mean() > 0.9
    assert alpha[30, :].mean() < 0.1
    canvas.stop_swipe()


def test_generate_sample_data_package(tmp_path):
    paths = generate_sample_data_package(tmp_path, size=64, n_geochem=20)
    for key in ['raster', 'truth', 'geochem', 'faults', 'deposits', 'readme']:
        assert paths[key].exists()
    import rasterio
    with rasterio.open(paths['raster']) as src:
        assert src.count == 6
        assert src.height == 64
        assert src.width == 64
    import pandas as pd
    df = pd.read_csv(paths['geochem'])
    assert len(df) == 20
    assert 'SiO2' in df.columns and 'Au_ppm' in df.columns
