# -*- coding: utf-8 -*-
"""
阶段2深化对话框/控制器接线测试（mock 主窗口，offscreen）。

用轻量 MockMainWindow 驱动 MLController 的三个方法：
  - run_ensemble：训练多模型 → 写 last_ensemble + 加两层图（均值/分歧）
  - run_calibration：写 last_calibration + 文本含 Brier
  - run_sensitivity：写 last_sensitivity + 文本含「敏感性」
不构造完整 MainWindow；沿用线程限制以免 OOM。
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('VECLIB_MAXIMUM_THREADS', '1')

import numpy as np
import pandas as pd
import pytest
import matplotlib
matplotlib.use('Agg')
from PyQt5.QtWidgets import QMessageBox
from sklearn.ensemble import RandomForestClassifier


class _Item:
    def __init__(self, text):
        self._t = text
    def text(self):
        return self._t


class _Text:
    def __init__(self):
        self.text = ''
    def setText(self, t):
        self.text = t


class _Figs:
    def __init__(self):
        self.figs = []
    def _show_figure_dialog(self, fig, title=''):
        self.figs.append((fig, title))


class MockMainWindow:
    def __init__(self):
        rng = np.random.default_rng(5)
        n = 120
        self.geochem_df = pd.DataFrame({
            'f0': rng.random(n), 'f1': rng.random(n),
            'f2': rng.random(n), 'f3': rng.random(n),
            'x': rng.random(n) * 10, 'y': rng.random(n) * 10,
            'label': (rng.random(n) > 0.5).astype(int),
        })
        self.combo_ml_features = type('C', (), {
            'selectedItems': lambda self: [_Item('f0'), _Item('f1'), _Item('f2'), _Item('f3')]
        })()
        self.combo_ml_label = type('C', (), {'currentText': lambda self: 'label'})()
        self.combo_ml_coords = type('C', (), {'currentText': lambda self: 'x,y'})()
        self.combo_raster_features = type('C', (), {
            'selectedItems': lambda self: [_Item('a'), _Item('b'), _Item('c'), _Item('d')]
        })()
        self.rs_data = type('R', (), {'shape': (20, 20)})()
        self.ml_params_widget = type('W', (), {'current_model_key': lambda self: 'random_forest'})()
        self.ml_tuning_widget = type('W', (), {
            'get_config': lambda self: {'cv': 4, 'use_smote': False, 'scaler': None}
        })()
        self.ml_text = _Text()
        self.figs = _Figs()
        self.added = []
        self.last_ensemble = self.last_calibration = self.last_sensitivity = None
        X = rng.random((100, 4))
        y = (X[:, 0] + X[:, 1] > 1.0).astype(int)
        model = RandomForestClassifier(n_estimators=15, random_state=0).fit(X, y)
        self.ml_result = {'model': model, 'scaler': None,
                          'X_train': X, 'y_train': y,
                          'feature_cols': ['f0', 'f1', 'f2', 'f3']}
        self.canvas = type('C', (), {'display_index': lambda self, a, title=None: None})()

    def _run_in_worker(self, func, cb, msg, *args, **kwargs):
        cb(func(*args, **kwargs))

    def _show_figure_dialog(self, fig, title=''):
        self.figs._show_figure_dialog(fig, title)

    def _add_layer(self, name, kind, arr):
        self.added.append((name, kind, np.asarray(arr).shape))


@pytest.fixture(autouse=True)
def patch_messageboxes(monkeypatch):
    monkeypatch.setattr(QMessageBox, 'information', lambda *a, **k: QMessageBox.Ok)
    monkeypatch.setattr(QMessageBox, 'warning', lambda *a, **k: QMessageBox.Ok)
    monkeypatch.setattr(QMessageBox, 'critical', lambda *a, **k: QMessageBox.Ok)


def _ctrl(mw):
    from rs_geology.gui.controllers.ml_controller import MLController
    ctrl = MLController(mw)
    ctrl._show_figure_dialog = lambda fig, title='': mw.figs._show_figure_dialog(fig, title)
    return ctrl


def test_run_ensemble():
    mw = MockMainWindow()
    ctrl = _ctrl(mw)
    # 绕过 GUI 特征栈构建，直接给固定 stack
    ctrl._stack_features = lambda selected: np.random.default_rng(9).random((20, 20, 4))
    ctrl.run_ensemble()
    assert mw.last_ensemble is not None
    assert len(mw.added) == 2
    assert '集成' in mw.ml_text.text


def test_run_calibration():
    mw = MockMainWindow()
    ctrl = _ctrl(mw)
    ctrl.run_calibration()
    assert mw.last_calibration is not None
    assert 'Brier' in mw.ml_text.text


def test_run_sensitivity():
    mw = MockMainWindow()
    ctrl = _ctrl(mw)
    ctrl.run_sensitivity()
    assert mw.last_sensitivity is not None
    assert '敏感性' in mw.ml_text.text
