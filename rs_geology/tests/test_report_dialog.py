# -*- coding: utf-8 -*-
"""
综合预测报告接线测试（mock 主窗口，offscreen）。

- _collect_report_meta 能把会话产物（有利度图/验证/特征重要性）收集为含 base64 图件的 meta
- 守卫：未生成任何有利度图时 generate_report 应提示而不崩溃
- ReportPreviewDialog 可构造并保存 HTML（不触发 exec_ 阻塞）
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
from PyQt5.QtWidgets import QApplication, QMessageBox, QFileDialog

from rs_geology.core.evidence import UnifiedGrid
from rs_geology.core.reporting.report import build_prospectivity_report
from rs_geology.gui.controllers.ml_controller import MLController
from rs_geology.gui.widgets.report_dialog import ReportPreviewDialog

GRID = (30, 30)


class MockMwReport:
    def __init__(self):
        rng = np.random.default_rng(5)
        self.last_prospectivity = (rng.random(GRID), '成矿有利度图', '随机森林')
        prob = rng.random(GRID)
        mask = (rng.random(GRID) > 0.7).astype(np.uint8)
        from rs_geology.core.ml.known_deposit_eval import validate_prospectivity
        self.last_validation = validate_prospectivity(
            prob, mask, nodata_mask=~np.isfinite(prob))
        self.ml_result = {'feature_importance': {'featA': 0.6, 'featB': 0.3}}
        self.deposit_points = np.array([[0.5, 0.5]])
        self.evidence_grid = UnifiedGrid.from_bounds((0.0, 0.0, 1.0, 1.0), 0.01, 'EPSG:4326')
        self.study_area = '研究区A'


class MockMwEmpty:
    last_prospectivity = None
    ml_result = None


@pytest.fixture(autouse=True)
def patch_messageboxes(monkeypatch):
    monkeypatch.setattr(QMessageBox, 'information', lambda *a, **k: QMessageBox.Ok)
    monkeypatch.setattr(QMessageBox, 'warning', lambda *a, **k: QMessageBox.Ok)
    monkeypatch.setattr(QMessageBox, 'critical', lambda *a, **k: QMessageBox.Ok)


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication(sys.argv)


def test_collect_report_meta():
    ctrl = MLController(MockMwReport())
    meta = ctrl._collect_report_meta()
    assert 'prospectivity_png' in meta and meta['prospectivity_png']
    assert 'validation_png' in meta and meta['validation_png']
    assert 'shap_png' in meta and meta['shap_png']
    assert meta['roc_auc'] is not None
    assert meta['deposit_n'] is not None
    assert meta['feature_importance'] == {'featA': 0.6, 'featB': 0.3}
    # meta 组装为 HTML 应含关键内容
    html = build_prospectivity_report(meta)
    assert '研究区A' in html and 'data:image/png;base64,' in html


def test_generate_report_guard_no_data(app):
    ctrl = MLController(MockMwEmpty())
    # 无有利度图/ML 结果 → 应提示并直接返回（不弹 report 对话框、不崩）
    ctrl.generate_report()


def test_report_dialog_construct_and_save(app, tmp_path, monkeypatch):
    html = build_prospectivity_report({'study_area': '研究区B',
                                       'feature_importance': {'x': 0.5}})
    dlg = ReportPreviewDialog(html, parent=None)
    out = tmp_path / 'report.html'
    monkeypatch.setattr(QFileDialog, 'getSaveFileName',
                        lambda *a, **k: (str(out), 'HTML (*.html)'))
    dlg._save()
    assert out.exists() and '综合信息成矿预测报告' in out.read_text(encoding='utf-8')
