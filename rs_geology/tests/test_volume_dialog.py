# -*- coding: utf-8 -*-
import os
import types
import matplotlib
matplotlib.use('Agg')
import numpy as np
import pytest
from PyQt5.QtWidgets import QApplication

app = QApplication.instance() or QApplication([])

from rs_geology.gui.controllers.ml_controller import MLController
from rs_geology.gui.widgets.volume_dialog import VolumeDialog
from rs_geology.core.ml.volume import make_volume_grid, build_volume_stack, volume_predict_map


class MockMainWindow:
    def __init__(self):
        self.rs_data = types.SimpleNamespace(shape=(20, 16))
        self.evidence_layers = None
        self.evidence_grid = None
        self.deposit_grid = None
        self.deposit_points = None
        self.deposit_mask = None
        self.ml_text = types.SimpleNamespace(setText=lambda *a, **k: None)
        self.canvas = types.SimpleNamespace(display_index=lambda *a, **k: None)
        self.ml_controller = None
        self.last_volume = None
        self.last_volume_fig = None

    def _add_layer(self, *a, **k):
        pass

    class _Combo:
        def selectedItems(self):
            return []
    combo_raster_features = _Combo()

    def _show_figure_dialog(self, fig, title=''):
        self.last_volume_fig = fig
        return fig


def _train_depth_model():
    from sklearn.ensemble import RandomForestClassifier
    rng = np.random.default_rng(1)
    n = 500
    x = rng.uniform(0, 1, n)
    y = rng.uniform(0, 1, n)
    depth = rng.uniform(-6000, 0, n)
    score = (x + y) * 0.5 + (depth > -3000) * 0.3
    z = (score + rng.normal(0, 0.1, n) > 0.55).astype(int)
    X = np.column_stack([x, y, depth])
    m = RandomForestClassifier(n_estimators=30, random_state=0, n_jobs=1)
    m.fit(X, z)
    return {'model': m, 'scaler': None, 'feature_cols': ['x', 'y', 'depth']}


@pytest.fixture
def mw():
    m = MockMainWindow()
    m.ml_controller = MLController(m)
    m.ml_result = _train_depth_model()
    m.ml_controller._show_figure_dialog = lambda fig, title='': setattr(m, 'last_volume_fig', fig) or fig
    return m


def test_volume_dialog_run(mw):
    # 构造 2 个 2D 证据层（x,y），深度作末特征由 volume_predict_map 追加 → 3 特征匹配模型
    fx = np.linspace(0, 1, 16)[None, :].repeat(20, axis=0).astype('float32')
    fy = np.linspace(0, 1, 20)[:, None].repeat(16, axis=1).astype('float32')
    mw.evidence_layers = {'x': fx, 'y': fy}
    mw.ml_controller.ml_result = _train_depth_model()
    mw.ml_controller.run_volume_prediction(depth_top=-2000, depth_bottom=-6000, n_layers=6)
    assert mw.last_volume is not None
    vol = mw.last_volume['volume']
    assert vol.shape == (20, 16, 6)
    assert mw.last_volume_fig is not None


def test_volume_dialog_opens(mw):
    dlg = VolumeDialog(mw)
    assert dlg.windowTitle() == '三维深部预测（体素）'
    # 设置参数并触发运行
    dlg.spin_top.setValue(-2000)
    dlg.spin_bottom.setValue(-6000)
    dlg.spin_n.setValue(6)
    fx = np.linspace(0, 1, 16)[None, :].repeat(20, axis=0).astype('float32')
    fy = np.linspace(0, 1, 20)[:, None].repeat(16, axis=1).astype('float32')
    mw.evidence_layers = {'x': fx, 'y': fy}
    dlg._run()
    assert mw.last_volume is not None
