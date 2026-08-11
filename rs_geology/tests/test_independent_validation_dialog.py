# -*- coding: utf-8 -*-
"""
独立时空验证控制器接线测试（mock 主窗口，offscreen）。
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
from PyQt5.QtWidgets import QMessageBox

from rs_geology.gui.controllers.ml_controller import MLController


class _Text:
    def __init__(self):
        self.text = ''
    def setText(self, t):
        self.text = t


class MockMainWindow:
    def __init__(self):
        rng = np.random.default_rng(5)
        prob = rng.random((40, 40))
        mask = np.zeros((40, 40), bool)
        for _ in range(10):
            r, c = rng.integers(0, 40, 2)
            mask[r, c] = True
            prob[r, c] = rng.uniform(0.7, 0.95)
        self.last_prospectivity = (prob, '成矿有利度图', '随机森林')
        self.deposit_mask = mask
        self.evidence_grid = None
        self.deposit_grid = None
        self.last_independent_validation = None
        self.last_independent_validation_fig = None
        self.ml_text = _Text()

    def _show_figure_dialog(self, fig, title=''):
        self.last_independent_validation_fig = fig


@pytest.fixture(autouse=True)
def patch_messageboxes(monkeypatch):
    monkeypatch.setattr(QMessageBox, 'information', lambda *a, **k: QMessageBox.Ok)
    monkeypatch.setattr(QMessageBox, 'warning', lambda *a, **k: QMessageBox.Ok)
    monkeypatch.setattr(QMessageBox, 'critical', lambda *a, **k: QMessageBox.Ok)


def test_run_independent_validation_writes_result():
    mw = MockMainWindow()
    mw.ml_controller = MLController(mw)
    mw.ml_controller._show_figure_dialog = lambda fig, title='': setattr(mw, 'last_independent_validation_fig', fig)
    mw.ml_controller.run_independent_validation()
    assert mw.last_independent_validation is not None
    iv = mw.last_independent_validation
    assert 'bootstrap' in iv and 'spatial_block' in iv and 'omission' in iv
    assert iv['overall_auc'] > 0.5
    assert mw.last_independent_validation_fig is not None


def test_run_independent_validation_guards():
    mw = MockMainWindow()
    mw.deposit_mask = None
    mw.ml_controller = MLController(mw)
    mw.ml_controller.run_independent_validation()
    # 缺矿点掩膜应安全退出
    assert mw.last_independent_validation is None
