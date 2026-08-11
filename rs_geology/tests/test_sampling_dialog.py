# -*- coding: utf-8 -*-
"""
负样本采样控制器接线测试（mock 主窗口，offscreen）。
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
from rs_geology.core.evidence import UnifiedGrid


class _Text:
    def __init__(self):
        self.text = ''
    def setText(self, t):
        self.text = t


class MockMainWindow:
    def __init__(self):
        rng = np.random.default_rng(4)
        self.deposit_points = rng.random((6, 2)) * 10  # 地理坐标
        self.evidence_grid = UnifiedGrid.from_bounds((0.0, 0.0, 10.0, 10.0), 0.1, 'EPSG:4326')
        self.deposit_grid = self.evidence_grid
        self.last_neg_sample_fig = None
        self.negative_points = None
        self.negative_sample_info = None
        self.ml_text = _Text()

    def _show_figure_dialog(self, fig, title=''):
        self.last_neg_sample_fig = fig


@pytest.fixture(autouse=True)
def patch_messageboxes(monkeypatch):
    monkeypatch.setattr(QMessageBox, 'information', lambda *a, **k: QMessageBox.Ok)
    monkeypatch.setattr(QMessageBox, 'warning', lambda *a, **k: QMessageBox.Ok)
    monkeypatch.setattr(QMessageBox, 'critical', lambda *a, **k: QMessageBox.Ok)


def test_run_negative_sampling_writes_results():
    mw = MockMainWindow()
    mw.ml_controller = MLController(mw)
    mw.ml_controller._show_figure_dialog = lambda fig, title='': setattr(mw, 'last_neg_sample_fig', fig)
    mw.ml_controller.run_negative_sampling(strategy='background', n_neg=30, exclude_radius=3.0)
    assert mw.negative_points is not None and len(mw.negative_points) == 30
    assert mw.negative_sample_info is not None
    assert mw.negative_sample_info['strategy'] == 'background'
    assert mw.last_neg_sample_fig is not None


def test_run_negative_sampling_declustered():
    mw = MockMainWindow()
    mw.ml_controller = MLController(mw)
    mw.ml_controller._show_figure_dialog = lambda fig, title='': setattr(mw, 'last_neg_sample_fig', fig)
    mw.ml_controller.run_negative_sampling(strategy='decluster', n_neg=15, decluster_k=15)
    assert mw.negative_points is not None
    assert mw.negative_sample_info['strategy'] == 'decluster'
