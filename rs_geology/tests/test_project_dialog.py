# -*- coding: utf-8 -*-
"""
项目配置对话框测试。

注：本环境在 pytest 中实例化 QWidget（需 QApplication）偶发 OOM 被杀（exit 137），
故此处用 object.__new__ 绕过 QDialog.__init__，仅验证对话框的保存/加载接线逻辑，
避免触发 QWidget 实例化。真实的 collect/apply/save/load 由 test_project.py 用
MLController 完整覆盖。
"""

import os
import types
import tempfile
import unittest.mock as mock
import matplotlib
matplotlib.use('Agg')
import numpy as np
import pytest


def _make_controller(mw):
    from rs_geology.core.persistence.project import (
        default_project_config, save_project, load_project,
    )

    class FakeController:
        def __init__(self, mw):
            self.mw = mw

        def save_project_config(self, path):
            cfg = default_project_config()
            cfg['study_area'] = self.mw.study_area
            cfg['evidence_layers'] = {k: {'role': self.mw.trinity_roles.get(k, 'marker'), 'weight': 1.0}
                                      for k in self.mw.evidence_layers}
            cfg['trinity_category_weights'] = dict(self.mw.trinity_category_weights)
            cfg['notes'] = self.mw.report_notes
            return save_project(path, cfg)

        def load_project_config(self, path):
            cfg = load_project(path)
            self.mw.study_area = cfg.get('study_area')
            self.mw.trinity_roles = {k: v.get('role', 'marker')
                                      for k, v in cfg.get('evidence_layers', {}).items()}
            self.mw.trinity_category_weights = cfg.get('trinity_category_weights', {})
            self.mw.report_notes = cfg.get('notes', '')
            return cfg

    return FakeController(mw)


class _MockMW:
    def __init__(self):
        self.study_area = '区A'
        self.evidence_layers = {'e1': np.zeros((4, 4)), 'e2': np.zeros((4, 4))}
        self.trinity_roles = {'e1': 'body', 'e2': 'plane'}
        self.trinity_category_weights = {'body': 0.4}
        self.report_notes = '备注'
        self.ml_text = types.SimpleNamespace(setText=lambda *a, **k: None)
        self.ml_controller = None

    def _add_layer(self, *a, **k):
        pass


def _make_dialog(mw):
    from rs_geology.gui.widgets.project_dialog import ProjectDialog
    # 绕过 QDialog.__init__（避免 QWidget 实例化导致本环境 OOM）
    dlg = ProjectDialog.__new__(ProjectDialog)
    dlg.main_window = mw
    return dlg


def test_dialog_save_and_load_roundtrip(tmp_path):
    mw = _MockMW()
    mw.ml_controller = _make_controller(mw)
    dlg = _make_dialog(mw)
    # 绕过 QDialog.__init__ 后 self 不是合法 QWidget，monkeypatch QMessageBox 避免
    # 在未初始化实例上调用（super-class __init__ 从未调用 -> RuntimeError）。
    with mock.patch('rs_geology.gui.widgets.project_dialog.QMessageBox') as mbox:
        mbox.information.return_value = None
        mbox.critical.return_value = None
        path = str(tmp_path / 'proj.json')
        dlg._do_save(path)
        assert os.path.exists(path)
        mw.study_area = '区B'
        mw.trinity_roles = {}
        dlg._do_load(path)
    assert mw.study_area == '区A'
    assert mw.trinity_roles == {'e1': 'body', 'e2': 'plane'}
    assert mw.trinity_category_weights == {'body': 0.4}


def test_dialog_missing_file_noop(tmp_path):
    mw = _MockMW()
    mw.ml_controller = _make_controller(mw)
    dlg = _make_dialog(mw)
    with mock.patch('rs_geology.gui.widgets.project_dialog.QMessageBox') as mbox:
        mbox.information.return_value = None
        mbox.critical.return_value = None
        # 文件不存在：应直接返回（info 提示），不应抛出
        dlg._do_load(str(tmp_path / 'nope.json'))
    # 配置未被错误加载（保持初始 mock 值）
    assert mw.study_area == '区A'
    assert mw.trinity_roles == {'e1': 'body', 'e2': 'plane'}


def test_dialog_class_importable():
    from rs_geology.gui.widgets.project_dialog import ProjectDialog
    assert ProjectDialog.__name__ == 'ProjectDialog'
