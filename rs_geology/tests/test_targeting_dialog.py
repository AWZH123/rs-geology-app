# -*- coding: utf-8 -*-
"""
找矿靶区对话框/控制器接线测试（mock 主窗口，offscreen）。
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

from rs_geology.gui.controllers.ml_controller import MLController
from rs_geology.gui.widgets.targeting_dialog import TargetingDialog


class _Text:
    def __init__(self):
        self.text = ''
    def setText(self, t):
        self.text = t


class MockMainWindow:
    def __init__(self):
        rng = np.random.RandomState(2)
        prob = np.full((30, 30), 0.2)
        prob[3:8, 3:8] = 0.9
        prob[20:24, 20:24] = 0.95
        self.last_prospectivity = (prob, '成矿有利度图', '随机森林')
        self.evidence_grid = None
        self.deposit_grid = None
        self.deposit_points = None
        self.last_targets = None
        self.last_targets_fig = None
        self.ml_text = _Text()
        self.canvas = type('C', (), {'display_index': lambda self, *a, **k: None})()
        self._added = None

    def _add_layer(self, name, kind, arr):
        self._added = (name, arr)


@pytest.fixture(autouse=True)
def patch_messageboxes(monkeypatch):
    monkeypatch.setattr(QMessageBox, 'information', lambda *a, **k: QMessageBox.Ok)
    monkeypatch.setattr(QMessageBox, 'warning', lambda *a, **k: QMessageBox.Ok)
    monkeypatch.setattr(QMessageBox, 'critical', lambda *a, **k: QMessageBox.Ok)


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication(sys.argv)


def test_run_targeting_writes_results(app):
    mw = MockMainWindow()
    mw.ml_controller = MLController(mw)
    targets = mw.ml_controller.run_targeting(threshold=0.7, min_area_px=5, method='mean_prob')
    assert isinstance(targets, list) and len(targets) == 2
    assert mw.last_targets is targets
    assert mw.last_targets_fig is not None
    assert mw._added[0] == '找矿靶区分布图'
    assert targets[0]['rank'] == 1


def test_dialog_preview_fills_table(app):
    mw = MockMainWindow()
    mw.ml_controller = MLController(mw)
    mw.ml_controller._show_figure_dialog = lambda fig, title='': None
    dlg = TargetingDialog(mw)
    dlg.spin_thr.setValue(0.70)
    dlg.spin_area.setValue(5)
    dlg._preview()
    assert dlg.table.rowCount() == 2
    assert mw.last_targets is not None
