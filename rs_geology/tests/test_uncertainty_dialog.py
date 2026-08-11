# -*- coding: utf-8 -*-
"""
不确定性量化对话框 + MLController.predict_uncertainty 接线测试（mock 主窗口，offscreen）。

覆盖：集成方差/贝叶斯成功加两层图；缺模型守卫；非随机森林模型降级提示；对话框触发。
不构造完整 MainWindow，避免重型初始化；沿用线程限制以免 OOM。
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('VECLIB_MAXIMUM_THREADS', '1')

import numpy as np
import pytest
import matplotlib
matplotlib.use('Agg')
from PyQt5.QtWidgets import QApplication, QMessageBox
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from rs_geology.gui.widgets.layer_tree import LayerItem
from rs_geology.gui.controllers.ml_controller import MLController
from rs_geology.gui.widgets.uncertainty_dialog import UncertaintyDialog

H, W = 24, 24


class _Item:
    def __init__(self, text):
        self._t = text
    def text(self):
        return self._t


class _Canvas:
    def display_index(self, arr, title=None):
        self.last = (arr, title)


class _MlText:
    def __init__(self):
        self.text = ''
    def setText(self, t):
        self.text = t


class _LayerTree:
    def __init__(self, layers):
        self._layers = {n: (None, LayerItem(n, dt, arr))
                        for n, (dt, arr) in layers.items()}
    def get_layer(self, name):
        e = self._layers.get(name)
        return e[1] if e else None


class _RSData:
    def __init__(self, shape):
        self.shape = shape


class _Combo:
    def __init__(self, items):
        self._items = [_Item(t) for t in items]
    def selectedItems(self):
        return self._items


class MockMainWindow:
    def __init__(self, with_model=True, rf=True):
        rng = np.random.default_rng(11)
        self.feature_cols = ['f0', 'f1', 'f2', 'f3']
        self._ml_feature_cols = self.feature_cols
        self.layer_tree = _LayerTree({f'f{i}': ('index', rng.random((H, W))) for i in range(4)})
        self.evidence_layers = {}
        self.rs_data = _RSData((H, W))
        self.canvas = _Canvas()
        self.ml_text = _MlText()
        self.added = []
        self.combo_raster_features = _Combo([f'[图层] f{i}' for i in range(4)])
        if with_model:
            X = rng.random((200, 4))
            y = (X[:, 0] + X[:, 1] > 1.0).astype(int)
            if rf:
                model = RandomForestClassifier(n_estimators=15, random_state=0).fit(X, y)
            else:
                model = LogisticRegression().fit(X, y)
            self.ml_result = {'model': model, 'scaler': None,
                              'X_train': X, 'y_train': y, 'feature_cols': self.feature_cols}
        else:
            self.ml_result = None
        # 供 UncertaintyDialog._run 直接调用 self.ml_controller.predict_uncertainty
        self.ml_controller = MLController(self)

    def _add_layer(self, name, kind, arr):
        self.added.append((name, kind, np.asarray(arr).shape))


@pytest.fixture(autouse=True)
def patch_messageboxes(monkeypatch):
    monkeypatch.setattr(QMessageBox, 'information', lambda *a, **k: QMessageBox.Ok)
    monkeypatch.setattr(QMessageBox, 'warning', lambda *a, **k: QMessageBox.Ok)
    monkeypatch.setattr(QMessageBox, 'critical', lambda *a, **k: QMessageBox.Ok)


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication(sys.argv)


def test_ensemble_adds_two_layers():
    mw = MockMainWindow(with_model=True, rf=True)
    MLController(mw).predict_uncertainty('ensemble_variance')
    assert len(mw.added) == 2
    assert any('不确定性' in n for n, _, _ in mw.added)


def test_bayesian_adds_two_layers():
    mw = MockMainWindow(with_model=True, rf=True)
    MLController(mw).predict_uncertainty('gaussian_process')
    assert len(mw.added) == 2


def test_guard_no_model():
    mw = MockMainWindow(with_model=False)
    MLController(mw).predict_uncertainty('ensemble_variance')
    assert len(mw.added) == 0


def test_rejects_non_rf():
    mw = MockMainWindow(with_model=True, rf=False)
    MLController(mw).predict_uncertainty('ensemble_variance')
    assert len(mw.added) == 0


def test_dialog_run(app):
    mw = MockMainWindow(with_model=True, rf=True)
    dlg = UncertaintyDialog(mw)
    dlg.combo_method.setCurrentText('贝叶斯（高斯过程）')
    dlg._run()
    assert len(mw.added) == 2
