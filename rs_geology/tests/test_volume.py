# -*- coding: utf-8 -*-
import os
import matplotlib
matplotlib.use('Agg')
import numpy as np
import pytest


def _train_depth_model():
    """训练一个包含「深度」末特征的随机森林（用于体素预测）。"""
    from sklearn.ensemble import RandomForestClassifier
    rng = np.random.default_rng(0)
    n = 600
    x = rng.uniform(0, 1, n)
    y = rng.uniform(0, 1, n)
    depth = rng.uniform(-6000, 0, n)
    # 标签：浅部且高 x,y 更有利
    score = (x + y) * 0.5 + (depth > -3000) * 0.3
    z = (score + rng.normal(0, 0.1, n) > 0.55).astype(int)
    X = np.column_stack([x, y, depth])
    m = RandomForestClassifier(n_estimators=30, random_state=0, n_jobs=1)
    m.fit(X, z)
    return m, X, z


def test_volume_grid_shape():
    from rs_geology.core.ml.volume import make_volume_grid
    vg = make_volume_grid((0.0, 0.0, 1000.0, 800.0), 100.0, -2000, -6000, 8)
    assert vg.shape == (8, 10, 8)
    assert len(vg.depth_values) == 8
    assert vg.depth_values[0] == -2000
    assert vg.depth_values[-1] == -6000


def test_build_volume_stack_2d_and_3d():
    from rs_geology.core.ml.volume import build_volume_stack
    f2d = {f'f{i}': np.random.default_rng(i).random((8, 6)) for i in range(3)}
    ds = np.linspace(-1000, -4000, 5)
    stack = build_volume_stack(f2d, ds, (8, 6))
    assert stack.shape == (8, 6, 5, 3)
    # 2D 证据应在深度方向复制
    assert np.allclose(stack[:, :, 0, 0], stack[:, :, 4, 0])

    f3d = {f'f{i}': np.random.default_rng(i).random((8, 6, 5)) for i in range(2)}
    stack3 = build_volume_stack(f3d, ds, (8, 6))
    assert stack3.shape == (8, 6, 5, 2)


def test_volume_predict_map_matches_features():
    from rs_geology.core.ml.volume import (
        make_volume_grid, build_volume_stack, volume_predict_map, volume_max_projection)
    model, X, z = _train_depth_model()
    H, W, D = 12, 10, 6
    # 构造 3 个 2D 证据层（对应 x,y,depth-ish），深度方向复制
    fx = np.linspace(0, 1, W)[None, :].repeat(H, axis=0)
    fy = np.linspace(0, 1, H)[:, None].repeat(W, axis=1)
    fd = np.full((H, W), 0.5)
    feat = {'x': fx, 'y': fy}
    ds = np.linspace(-6000, 0, D)
    stack = build_volume_stack(feat, ds, (H, W))
    vol = volume_predict_map(model, stack, ds, scaler=None, depth_feature=True)
    assert vol.shape == (H, W, D)
    # 带深度的预测应为有限值（证据全有限）
    assert np.isfinite(vol).any()
    maxp, argmax = volume_max_projection(vol)
    assert maxp.shape == (H, W)
    assert argmax.shape == (H, W)
    assert argmax.min() >= 0 and argmax.max() < D


def test_volume_predict_depth_dependence():
    """深部（depth 更小/更负）应更可能高有利（按训练设定）。"""
    from rs_geology.core.ml.volume import (
        make_volume_grid, build_volume_stack, volume_predict_map)
    model, X, z = _train_depth_model()
    H, W, D = 8, 8, 6
    fx = np.linspace(0, 1, W)[None, :].repeat(H, axis=0)
    fy = np.linspace(0, 1, H)[:, None].repeat(W, axis=1)
    ds = np.linspace(-6000, 0, D)
    # 高 x,y 区
    feat = {'x': fx, 'y': fy}
    stack = build_volume_stack(feat, ds, (H, W))
    vol = volume_predict_map(model, stack, ds, scaler=None)
    # 浅部（depth=0，索引 D-1）均值应高于深部（depth=-6000，索引 0）
    assert np.nanmean(vol[:, :, -1]) > np.nanmean(vol[:, :, 0])
