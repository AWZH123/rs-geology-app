# -*- coding: utf-8 -*-
"""
空间交叉验证对话框/控制器接线测试（mock 主窗口，offscreen）。

用轻量 MockMainWindow 驱动 MLController.run_spatial_cv：
  - 同步 _run_in_worker → 完成后 mw.last_spatial_cv 被写入
  - 文本含「空间 CV」结论行
  - _show_figure_dialog 被调用（图件已生成）
  - 缺坐标列时安全退出（不崩）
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
import pandas as pd
import pytest
import matplotlib
matplotlib.use('Agg')
from PyQt5.QtWidgets import QMessageBox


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
    def __init__(self, with_coords=True):
        rng = np.random.default_rng(7)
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
        self.combo_ml_coords = type('C', (), {
            'currentText': lambda self: ('x,y' if with_coords else '')
        })()
        self.ml_params_widget = type('W', (), {'current_model_key': lambda self: 'random_forest'})()
        self.ml_tuning_widget = type('W', (), {
            'get_config': lambda self: {'cv': 4, 'use_smote': False, 'scaler': None}
        })()
        self.ml_text = _Text()
        self.figs = _Figs()
        self.last_spatial_cv = None

    def _run_in_worker(self, func, cb, msg, *args, **kwargs):
        cb(func(*args, **kwargs))

    def _show_figure_dialog(self, fig, title=''):
        self.figs._show_figure_dialog(fig, title)


@pytest.fixture(autouse=True)
def patch_messageboxes(monkeypatch):
    monkeypatch.setattr(QMessageBox, 'information', lambda *a, **k: QMessageBox.Ok)
    monkeypatch.setattr(QMessageBox, 'warning', lambda *a, **k: QMessageBox.Ok)
    monkeypatch.setattr(QMessageBox, 'critical', lambda *a, **k: QMessageBox.Ok)


def test_run_spatial_cv_writes_result():
    from rs_geology.gui.controllers.ml_controller import MLController
    mw = MockMainWindow(with_coords=True)
    ctrl = MLController(mw)
    # 用记录器替换真实 _show_figure_dialog（其会构造 QDialog(parent=mw) 并模态阻塞）
    ctrl._show_figure_dialog = lambda fig, title='': mw.figs._show_figure_dialog(fig, title)
    ctrl.run_spatial_cv()
    assert mw.last_spatial_cv is not None
    assert 'spatial' in mw.last_spatial_cv
    assert '空间 CV' in mw.ml_text.text
    assert len(mw.figs.figs) == 1


def test_run_spatial_cv_no_coords_guards():
    from rs_geology.gui.controllers.ml_controller import MLController
    mw = MockMainWindow(with_coords=False)
    MLController(mw).run_spatial_cv()
    # 无坐标列应安全退出，不写入结果
    assert mw.last_spatial_cv is None
