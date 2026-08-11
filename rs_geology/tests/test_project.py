# -*- coding: utf-8 -*-
import os
import types
import matplotlib
matplotlib.use('Agg')
import numpy as np
import pytest

from rs_geology.core.persistence.project import (
    default_project_config, save_project, load_project, update_config,
)


def test_save_load_roundtrip(tmp_path):
    cfg = default_project_config()
    cfg['study_area'] = '测试区'
    cfg['evidence_layers'] = {'a': {'role': 'body', 'weight': 1.0}}
    cfg['trinity_category_weights'] = {'body': 0.4}
    path = tmp_path / 'proj.json'
    save_project(str(path), cfg)
    loaded = load_project(str(path))
    assert loaded['study_area'] == '测试区'
    assert loaded['evidence_layers']['a']['role'] == 'body'
    assert loaded['trinity_category_weights']['body'] == 0.4
    assert '_format' not in loaded


def test_load_invalid_file(tmp_path):
    path = tmp_path / 'bad.json'
    path.write_text('{"foo": 1}')
    with pytest.raises(ValueError):
        load_project(str(path))


def test_update_config():
    cfg = default_project_config()
    cfg2 = update_config(cfg, study_area='X', resolution=500)
    assert cfg2['study_area'] == 'X'
    assert cfg2['resolution'] == 500
    assert cfg['study_area'] == '未命名研究区'  # 原对象未被修改


class _Mock:
    def __init__(self):
        self.study_area = '区A'
        self.evidence_layers = {'e1': np.zeros((4, 4)), 'e2': np.zeros((4, 4))}
        self.trinity_roles = {'e1': 'body', 'e2': 'plane'}
        self.trinity_category_weights = {'body': 0.4, 'plane': 0.3}
        self.report_notes = '备注'
        self.ml_result = {'model_key': 'random_forest', 'model_params': {'n_estimators': 100}}
        self.evidence_grid = types.SimpleNamespace(crs='EPSG:32650', resolution=250.0)
        self._project_targeting = {}
        self.ml_text = types.SimpleNamespace(setText=lambda *a, **k: None)


def test_collect_and_apply_roundtrip():
    from rs_geology.gui.controllers.ml_controller import MLController
    src = _Mock()
    src.ml_controller = MLController(src)
    cfg = src.ml_controller.collect_project_config()
    assert cfg['study_area'] == '区A'
    assert cfg['model']['model_key'] == 'random_forest'
    assert cfg['evidence_layers']['e1']['role'] == 'body'
    assert cfg['resolution'] == 250.0

    # 应用到新的空白 mw
    dst = types.SimpleNamespace(
        study_area=None, evidence_layers={'e1': None, 'e2': None},
        trinity_roles=None, trinity_category_weights=None, report_notes=None,
        ml_text=types.SimpleNamespace(setText=lambda *a, **k: None),
        _project_targeting={},
    )
    dst.ml_controller = MLController(dst)
    dst.ml_controller.apply_project_config(cfg)
    assert dst.study_area == '区A'
    assert dst.trinity_roles == {'e1': 'body', 'e2': 'plane'}
    assert dst.trinity_category_weights == {'body': 0.4, 'plane': 0.3}
    assert dst.report_notes == '备注'
