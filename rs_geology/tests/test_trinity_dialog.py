# -*- coding: utf-8 -*-
"""
三位一体证据组织对话框接线测试（mock 主窗口，offscreen）。

用轻量 MockMainWindow 驱动 `TrinityDialog`：
  - 默认角色按关键词启发式加载
  - 修改角色后「生成」会写入 mw.trinity_roles 并调用 MLController.build_trinity_map
  - 预览会调用 _show_figure_dialog
不构造完整 MainWindow，避免重型初始化；沿用线程限制以免 OOM。
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('VECLIB_MAXIMUM_THREADS', '1')

import types

import numpy as np
import pytest
import matplotlib
matplotlib.use('Agg')
from PyQt5.QtWidgets import QApplication, QMessageBox

from rs_geology.gui.controllers.ml_controller import MLController
from rs_geology.gui.widgets.trinity_dialog import TrinityDialog
from rs_geology.core.ml.trinity import ROLE_LABELS, MINERALIZATION_MARKER


class _Text:
    def __init__(self):
        self.text = ''
    def setText(self, t):
        self.text = t


class MockMainWindow:
    def __init__(self):
        rng = np.random.RandomState(1)
        self.evidence_layers = {
            '侵入岩体': rng.rand(8, 8),
            '断裂密度': rng.rand(8, 8),
            '羟基蚀变': rng.rand(8, 8),
        }
        self.trinity_roles = None
        self.trinity_category_weights = None
        self.last_trinity = None
        self.ml_text = _Text()
        self.evidence_grid = None
        self.deposit_points = None
        self.canvas = types.SimpleNamespace(display_index=lambda *a, **k: None)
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


def test_dialog_assign_and_generate(app):
    mw = MockMainWindow()
    mw.ml_controller = MLController(mw)
    dlg = TrinityDialog(mw)
    assert '侵入岩体' in dlg.role_combos
    dlg.role_combos['断裂密度'].setCurrentText(ROLE_LABELS[MINERALIZATION_MARKER])
    dlg._generate()
    assert mw.trinity_roles is not None
    assert mw.trinity_roles['侵入岩体'] == 'geological_body'
    assert mw.trinity_roles['断裂密度'] == MINERALIZATION_MARKER
    assert mw.last_trinity is not None
    assert mw._added[0] == '三位一体综合有利度图'


def test_dialog_preview_no_crash(app):
    mw = MockMainWindow()
    mw.ml_controller = MLController(mw)
    mw.ml_controller._show_figure_dialog = lambda fig, title: setattr(mw, 'preview_title', title)
    dlg = TrinityDialog(mw)
    dlg._preview()
    assert getattr(mw, 'preview_title', None) == '三位一体综合有利度图'
