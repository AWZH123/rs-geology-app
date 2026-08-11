# -*- coding: utf-8 -*-
"""
批次 4 阶段1 知识驱动集成对话框接线测试（mock 主窗口，offscreen）。

用轻量 MockMainWindow 驱动 `ProspectivityIntegrationDialog` 的三种方法：
  - WofE（需矿点掩膜）/ AHP / Fuzzy  -> _on_done 应加层 + 置 last_prospectivity + 写 ml_text
并验证两个守卫分支：未选证据层 / WofE 缺矿点掩膜。
（不构造完整 MainWindow，避免重型初始化；沿用 test_gui_integration 的线程限制以免 OOM。）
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
from PyQt5.QtWidgets import QApplication

from rs_geology.gui.widgets.prospectivity_integration_dialog import (
    ProspectivityIntegrationDialog,
)

GRID = (20, 20)


class _Canvas:
    def display_index(self, arr, title=None):
        self.last = (arr, title)


class _MlText:
    def __init__(self):
        self.text = ''
    def setText(self, t):
        self.text = t


class MockMainWindow:
    def __init__(self, evidence, deposit_mask=None):
        self.evidence_layers = evidence
        self.deposit_mask = deposit_mask
        self.last_prospectivity = None
        self.added = []
        self.canvas = _Canvas()
        self.ml_text = _MlText()

    def _run_in_worker(self, func, callback, msg, *args):
        # 同步执行（真实实现走后台线程，结果回主线程回调）
        callback(func(*args))

    def _add_layer(self, name, kind, arr):
        self.added.append((name, kind, np.asarray(arr).shape))


def _make_evidence():
    rng = np.random.default_rng(7)
    return {n: rng.random(GRID).astype(np.float32)
            for n in ('fault_dist', 'litho_code', 'contact')}


def _make_deposit():
    rng = np.random.default_rng(7)
    return (rng.random(GRID) > 0.6).astype(np.uint8)


def _select_all(dialog):
    for i in range(dialog.list_evidence.count()):
        dialog.list_evidence.item(i).setSelected(True)


@pytest.fixture(autouse=True)
def patch_messageboxes(monkeypatch):
    """屏蔽模态消息框，避免 _on_done 的「完成」对话框在测试中阻塞。"""
    from PyQt5.QtWidgets import QMessageBox
    monkeypatch.setattr(QMessageBox, 'information', lambda *a, **k: QMessageBox.Ok)
    monkeypatch.setattr(QMessageBox, 'warning', lambda *a, **k: QMessageBox.Ok)
    monkeypatch.setattr(QMessageBox, 'critical', lambda *a, **k: QMessageBox.Ok)


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication(sys.argv)


@pytest.fixture
def evidence():
    return _make_evidence()


def test_dialog_builds(app, evidence):
    mw = MockMainWindow(evidence, deposit_mask=_make_deposit())
    dlg = ProspectivityIntegrationDialog(mw)
    assert dlg.combo_method.count() == 3
    assert dlg.list_evidence.count() == len(evidence)


def test_wofe_run(app, evidence):
    mw = MockMainWindow(evidence, deposit_mask=_make_deposit())
    dlg = ProspectivityIntegrationDialog(mw)
    dlg.combo_method.setCurrentText('WofE')
    _select_all(dlg)
    dlg._on_run()
    assert len(mw.added) == 1 and mw.added[0][0] == '有利度图-WofE'
    assert mw.last_prospectivity is not None
    assert '方法: WofE' in mw.ml_text.text
    assert 'Contrast' in mw.ml_text.text


def test_ahp_run(app, evidence):
    mw = MockMainWindow(evidence, deposit_mask=_make_deposit())
    dlg = ProspectivityIntegrationDialog(mw)
    dlg.combo_method.setCurrentText('AHP')
    _select_all(dlg)
    dlg._on_run()
    assert mw.added[0][0] == '有利度图-AHP'
    assert '权重' in mw.ml_text.text and 'CR=' in mw.ml_text.text


def test_fuzzy_run(app, evidence):
    mw = MockMainWindow(evidence, deposit_mask=_make_deposit())
    dlg = ProspectivityIntegrationDialog(mw)
    dlg.combo_method.setCurrentText('Fuzzy')
    _select_all(dlg)
    dlg._on_run()
    assert mw.added[0][0] == '有利度图-Fuzzy'


def test_wofe_missing_deposit_guard(app, evidence):
    mw = MockMainWindow(evidence, deposit_mask=None)
    dlg = ProspectivityIntegrationDialog(mw)
    dlg.combo_method.setCurrentText('WofE')
    _select_all(dlg)
    before = len(mw.added)
    dlg._on_run()
    assert len(mw.added) == before, "缺矿点不应生成有利度图"


def test_no_evidence_guard(app, evidence):
    mw = MockMainWindow(evidence, deposit_mask=_make_deposit())
    dlg = ProspectivityIntegrationDialog(mw)
    dlg.combo_method.setCurrentText('AHP')
    # 不选任何证据层
    before = len(mw.added)
    dlg._on_run()
    assert len(mw.added) == before, "未选证据层不应运行"
