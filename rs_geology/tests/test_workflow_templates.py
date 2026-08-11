# -*- coding: utf-8 -*-
"""批次②：工作流模板库与三位一体算子测试。"""

import numpy as np
import pytest

from rs_geology.core.workflow import Workflow, validate_workflow, WorkflowContext
from rs_geology.core.workflow_templates import (
    TEMPLATES, list_templates, get_template, build_workflow)


def test_templates_are_valid():
    for name in list_templates():
        errs = validate_workflow(get_template(name))
        assert errs == [], f"{name} 校验失败: {errs}"


def test_build_workflow_returns_workflow():
    wf = build_workflow('hydrothermal_alteration',
                        {'folder': '/tmp/x', 'output_dir': '/tmp/o'})
    assert isinstance(wf, Workflow)
    assert len(wf.steps) >= 2


def test_trinity_composite_op_unit():
    ctx = WorkflowContext({'output_dir': '/tmp'})
    ctx.variables['evidence_layers'] = {
        'alteration_iron': np.random.default_rng(0).random((20, 20)).astype(np.float32),
        'alteration_hydroxyl': np.random.default_rng(1).random((20, 20)).astype(np.float32),
    }
    wf = Workflow(steps=[{'name': 't', 'op': 'trinity_composite', 'params': {}}])
    wf._execute_step(ctx, wf.steps[0])
    assert 'trinity_map' in ctx.variables
    assert ctx.variables['trinity_map'].shape == (20, 20)
    assert ctx.variables['trinity_info']['n_marker'] >= 2


def test_trinity_template_end_to_end(tmp_path):
    wf = build_workflow('comprehensive_prediction_trinity',
                        {'output_dir': str(tmp_path)})
    wf.steps[0].params['size'] = 32  # 缩小尺寸加速
    ctx = wf.run()
    assert 'trinity_map' in ctx.variables
    assert ctx.variables['trinity_map'].shape == (32, 32)
    out = tmp_path / 'trinity_map.tif'
    if out.exists():
        import rasterio
        with rasterio.open(out) as ds:
            assert ds.read(1).shape == (32, 32)


def test_alteration_template_end_to_end(tmp_path):
    from rs_geology.core.sample_data import generate_sample_data_package
    pkg = generate_sample_data_package(tmp_path / 'sample')
    wf = build_workflow('hydrothermal_alteration', {
        'folder': str(pkg['raster'].parent),
        'output_dir': str(tmp_path / 'out'),
    })
    ctx = wf.run()
    out = tmp_path / 'out' / 'alteration_combined.tif'
    assert out.exists(), "综合蚀变图未导出"
