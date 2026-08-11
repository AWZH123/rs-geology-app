# -*- coding: utf-8 -*-
"""
规范成图对话框接线测试（mock 主窗口，offscreen）。

用轻量 MockMainWindow 驱动 `CartographyDialog`：
  - 成矿有利度图 / 综合蚀变图 / 证据层概览 三种类型均可出图并调用 _show_figure_dialog
  - 守卫：未生成有利度图时不应出图
不构造完整 MainWindow，避免重型初始化；沿用线程限制以免 OOM。
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

# 限制线程数，避免 macOS 下 Qt 与 BLAS 多线程冲突 / OOM
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('VECLIB_MAXIMUM_THREADS', '1')

import numpy as np
import pytest
import matplotlib
matplotlib.use('Agg')
from PyQt5.QtWidgets import QApplication, QMessageBox

from rs_geology.gui.widgets.layer_tree import LayerItem
from rs_geology.core.evidence import UnifiedGrid
from rs_geology.gui.widgets.cartography_dialog import CartographyDialog

GRID = (30, 30)


class _LayerTree:
    def __init__(self, layers):
        self._layers = {n: (None, LayerItem(n, dt, arr))
                        for n, (dt, arr) in layers.items()}
    def get_layer(self, name):
        e = self._layers.get(name)
        return e[1] if e else None


class _MlController:
    def __init__(self):
        self.figs = []
    def _show_figure_dialog(self, fig, title=''):
        self.figs.append((fig, title))


class MockMainWindow:
    def __init__(self, layer_items, evidence, last_prosp, deposit_points, grid):
        self.layer_tree = _LayerTree(layer_items)
        self.evidence_layers = evidence
        self.last_prospectivity = last_prosp
        self.deposit_points = deposit_points
        self.evidence_grid = grid
        self.ml_controller = _MlController()


def _make_mw(last_prospectivity=True):
    rng = np.random.default_rng(3)
    layer_items = {
        '铁染蚀变': ('index', rng.random(GRID)),
        '羟基蚀变': ('index', rng.random(GRID)),
        '粘土蚀变': ('index', rng.random(GRID)),
        '坡度': ('gray', rng.random(GRID)),
    }
    evidence = {'fault_dist': rng.random(GRID), 'contact': rng.random(GRID)}
    lp = (rng.random(GRID), '成矿有利度图', '随机森林') if last_prospectivity else None
    pts = np.array([[0.5, 0.5], [0.3, 0.6]])
    grid = UnifiedGrid.from_bounds((0.0, 0.0, 1.0, 1.0), 0.01, 'EPSG:4326')
    return MockMainWindow(layer_items, evidence, lp, pts, grid)


@pytest.fixture(autouse=True)
def patch_messageboxes(monkeypatch):
    monkeypatch.setattr(QMessageBox, 'information', lambda *a, **k: QMessageBox.Ok)
    monkeypatch.setattr(QMessageBox, 'warning', lambda *a, **k: QMessageBox.Ok)
    monkeypatch.setattr(QMessageBox, 'critical', lambda *a, **k: QMessageBox.Ok)


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication(sys.argv)


def test_dialog_builds(app):
    mw = _make_mw()
    dlg = CartographyDialog(mw)
    assert dlg.combo_type.count() == 3
    # 利度面板已填充叠加层下拉（含"无"）
    assert dlg.combo_overlay.count() >= 1


def test_prospectivity_preview(app):
    mw = _make_mw()
    dlg = CartographyDialog(mw)
    dlg.combo_type.setCurrentText('成矿有利度图')
    dlg._preview()
    assert len(mw.ml_controller.figs) == 1
    assert '成矿有利度图' in mw.ml_controller.figs[0][1]


def test_alteration_preview(app):
    mw = _make_mw()
    dlg = CartographyDialog(mw)
    dlg.combo_type.setCurrentText('综合蚀变图')
    dlg.combo_red.setCurrentText('铁染蚀变')
    dlg.combo_green.setCurrentText('羟基蚀变')
    dlg.combo_blue.setCurrentText('粘土蚀变')
    dlg._preview()
    assert len(mw.ml_controller.figs) == 1
    assert '综合蚀变图' in mw.ml_controller.figs[0][1]


def test_overview_preview(app):
    mw = _make_mw()
    dlg = CartographyDialog(mw)
    dlg.combo_type.setCurrentText('证据层概览')
    for i in range(dlg.list_over.count()):
        dlg.list_over.item(i).setSelected(True)
    dlg._preview()
    assert len(mw.ml_controller.figs) == 1
    assert '证据层概览' in mw.ml_controller.figs[0][1]


def test_no_prospectivity_guard(app):
    mw = _make_mw(last_prospectivity=False)
    dlg = CartographyDialog(mw)
    dlg.combo_type.setCurrentText('成矿有利度图')
    dlg._preview()
    # 未生成有利度图 → 应弹 critical 且未出图
    assert len(mw.ml_controller.figs) == 0
