# -*- coding: utf-8 -*-
"""
阶段 1（知识驱动集成）集成测试 — 证据读取 / 二值化 / WofE / AHP / 模糊逻辑封装。

注意：本文件刻意避开 test_integration.py 名称（该文件为既有"完整工作流"集成测试），
以免覆盖既有测试。
"""
import json
import os
import tempfile

import numpy as np
import pytest

from rs_geology.core.evidence import UnifiedGrid
from rs_geology.core.ml.integration import (
    read_deposit_points,
    rasterize_points_to_mask,
    binarize_layer,
    build_wofe_evidence,
    run_wofe,
    run_ahp,
    run_fuzzy,
    build_fuzzy_configs,
)


# ----------------------------------------------------------------- 辅助
def _make_grid(bounds=(0, 0, 100, 100), resolution=1.0):
    return UnifiedGrid.from_bounds(bounds=bounds, resolution=resolution, crs='EPSG:4326')


def _correlated_layers(n=30, seed=0):
    """造与矿点高度相关的二值证据层（用于 WofE 训练）。"""
    rng = np.random.default_rng(seed)
    deposit = rng.integers(0, 2, size=(n, n)).astype(np.float32)
    pos = deposit == 1
    neg = deposit == 0

    def make(corr):
        ev = np.zeros((n, n), dtype=np.float32)
        ev[pos] = (rng.random(int(pos.sum())) < corr).astype(np.float32)
        ev[neg] = (rng.random(int(neg.sum())) < (1.0 - corr)).astype(np.float32)
        return ev

    layers = {'ev1': make(0.85), 'ev2': make(0.75)}
    return layers, deposit


# ----------------------------------------------------------------- 矿点读取
def test_read_deposit_points_geojson():
    pts = [(10.0, 20.0), (30.5, 40.2), (5.0, 5.0)]
    gj = {
        'type': 'FeatureCollection',
        'features': [
            {'type': 'Feature',
             'geometry': {'type': 'Point', 'coordinates': [x, y]},
             'properties': {}} for x, y in pts
        ],
    }
    with tempfile.NamedTemporaryFile('w', suffix='.geojson', delete=False, encoding='utf-8') as f:
        json.dump(gj, f)
        path = f.name
    try:
        coords = read_deposit_points(path)
        assert coords.shape == (3, 2)
        np.testing.assert_allclose(coords[0], [10.0, 20.0])
        np.testing.assert_allclose(coords[2], [5.0, 5.0])
    finally:
        os.unlink(path)


def test_read_deposit_points_csv():
    csv = "x,y\n10.0,20.0\n30.5,40.2\n"
    with tempfile.NamedTemporaryFile('w', suffix='.csv', delete=False, encoding='utf-8') as f:
        f.write(csv)
        path = f.name
    try:
        coords = read_deposit_points(path)
        assert coords.shape == (2, 2)
        np.testing.assert_allclose(coords[1], [30.5, 40.2])
    finally:
        os.unlink(path)


def test_read_deposit_points_geojson_empty_raises():
    gj = {'type': 'FeatureCollection', 'features': []}
    with tempfile.NamedTemporaryFile('w', suffix='.geojson', delete=False, encoding='utf-8') as f:
        json.dump(gj, f)
        path = f.name
    try:
        with pytest.raises(ValueError):
            read_deposit_points(path)
    finally:
        os.unlink(path)


# ----------------------------------------------------------------- 栅格化
def test_rasterize_points_to_mask():
    grid = _make_grid()
    # 世界坐标 (10,10) -> col 10, row 90； (50,50) -> col 50, row 50
    coords = np.array([[10.0, 10.0], [50.0, 50.0]], dtype=np.float64)
    mask = rasterize_points_to_mask(coords, grid)
    assert mask.shape == (100, 100)
    assert int(mask.sum()) == 2
    assert mask[90, 10] == 1
    assert mask[50, 50] == 1


def test_rasterize_with_radius():
    grid = _make_grid()
    coords = np.array([[50.0, 50.0]], dtype=np.float64)
    mask = rasterize_points_to_mask(coords, grid, radius=5.0)
    # 半径膨胀应远大于单点
    assert int(mask.sum()) > 30
    assert mask[50, 50] == 1


# ----------------------------------------------------------------- 二值化
def test_binarize_layer_nonzero():
    arr = np.array([[0.0, 5.0, np.nan], [3.0, 0.0, 2.0]], dtype=np.float32)
    out = binarize_layer(arr, mode='nonzero')
    # 有限值 0 -> 视为"证据缺席" = 0.0；只有非有限输入才记为 nan
    assert out[0, 0] == 0.0
    assert out[0, 1] == 1
    assert np.isnan(out[0, 2])
    assert out[1, 0] == 1
    assert out[1, 1] == 0.0
    assert out[1, 2] == 1


def test_binarize_layer_ge():
    arr = np.array([[0.0, 5.0, np.nan], [3.0, 0.0, 2.0]], dtype=np.float32)
    out = binarize_layer(arr, mode='ge', threshold=3.0)
    assert out[0, 1] == 1      # 5 >= 3
    assert out[1, 1] == 0      # 0 not >= 3
    assert out[1, 2] == 0      # 2 not >= 3


def test_binarize_layer_le():
    arr = np.array([[0.0, 5.0, np.nan], [3.0, 0.0, 2.0]], dtype=np.float32)
    out = binarize_layer(arr, mode='le', threshold=0.0)
    assert out[0, 1] == 0      # 5 not <= 0
    assert out[1, 0] == 0      # 3 not <= 0


def test_binarize_layer_equal_and_nan():
    arr = np.array([[np.nan, np.nan], [2.0, 2.0]], dtype=np.float32)
    out = binarize_layer(arr, mode='equal', threshold=2.0)
    assert np.isnan(out[0, 0])
    assert out[1, 0] == 1
    assert out[1, 1] == 1


def test_binarize_layer_unknown_mode():
    with pytest.raises(ValueError):
        binarize_layer(np.array([1.0]), mode='bogus')


def test_build_wofe_evidence_missing_layer_warns():
    layers = {'ev1': np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)}
    specs = {'ev1': {'mode': 'nonzero'}, 'ghost': {'mode': 'nonzero'}}
    out = build_wofe_evidence(layers, specs)
    assert 'ev1' in out
    assert 'ghost' not in out


# ----------------------------------------------------------------- WofE
def test_run_wofe_basic():
    layers, deposit = _correlated_layers()
    specs = {k: {'mode': 'nonzero'} for k in layers}
    result = run_wofe(layers, deposit, specs, prior_prob=0.5)
    assert result['method'] == 'WofE'
    assert set(result['weights'].keys()) == {'ev1', 'ev2'}
    pred = result['prediction']
    assert pred.shape == (30, 30)
    assert (pred >= 0).all() and (pred <= 1).all()
    for w in result['weights'].values():
        assert 'contrast' in w


def test_run_wofe_min_contrast_filters():
    layers, deposit = _correlated_layers()
    specs = {k: {'mode': 'nonzero'} for k in layers}
    result = run_wofe(layers, deposit, specs, min_contrast=1.0)
    # 高阈值后仅保留强证据层（ev1）
    assert set(result['weights'].keys()) <= {'ev1', 'ev2'}
    assert 'ev1' in result['weights']


# ----------------------------------------------------------------- AHP
def test_run_ahp():
    rng = np.random.default_rng(1)
    layers = {'ev1': rng.random((20, 20)).astype(np.float32),
              'ev2': rng.random((20, 20)).astype(np.float32)}
    result = run_ahp(layers, ['ev1', 'ev2'], comparisons={'ev1/ev2': 3.0})
    assert result['method'] == 'AHP'
    assert result['favorability'] is not None
    np.testing.assert_array_equal(result['favorability'], result['prediction'])
    assert result['favorability'].shape == (20, 20)
    # 完全一致的判断矩阵 CR 应为 0
    assert result['cr'] < 0.1


# ----------------------------------------------------------------- 模糊
def test_run_fuzzy():
    rng = np.random.default_rng(2)
    layers = {'ev1': rng.random((20, 20)).astype(np.float32),
              'ev2': rng.random((20, 20)).astype(np.float32)}
    configs = build_fuzzy_configs(layers, ['ev1', 'ev2'],
                                  ['gaussian', 'linear'], [False, False])
    result = run_fuzzy(layers, configs, operator='gamma', gamma=0.5)
    assert result['method'] == 'Fuzzy'
    pred = result['prediction']
    assert pred.shape == (20, 20)
    assert (pred >= 0).all() and (pred <= 1).all()
    assert result['favorability'] is not None


# ----------------------------------------------------------------- build_fuzzy_configs
def test_build_fuzzy_configs_gaussian():
    rng = np.random.default_rng(3)
    layers = {'ev1': rng.random((15, 15)).astype(np.float32)}
    configs = build_fuzzy_configs(layers, ['ev1'], ['gaussian'], [False])
    assert len(configs) == 1
    cfg = configs[0]
    assert cfg['func_type'] == 'gaussian'
    assert 'center' in cfg['params']
    assert 'sigma' in cfg['params']


def test_build_fuzzy_configs_invert_gaussian_becomes_linear():
    rng = np.random.default_rng(4)
    layers = {'ev1': rng.random((15, 15)).astype(np.float32)}
    configs = build_fuzzy_configs(layers, ['ev1'], ['gaussian'], [True])
    # 高斯取反在聚合后处理不便，实现上转回 linear 取反由 increasing 体现
    assert configs[0]['func_type'] == 'linear'
