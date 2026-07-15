# -*- coding: utf-8 -*-
"""阶段三新增功能单元测试。"""

import numpy as np
import pandas as pd
import pytest

from rs_geology.core.ml.weights_of_evidence import wofe_pipeline, wofe_table
from rs_geology.core.ml.fuzzy_logic import fuzzy_pipeline
from rs_geology.core.ml.ahp import ahp_pipeline
from rs_geology.core.ml.spatial_features import (
    distance_to_features, point_density, buffer_zone, build_spatial_feature_stack,
)
from rs_geology.core.ml.explain import partial_dependence, partial_dependence_2d
from rs_geology.core.ml.prospectivity import random_forest_prospectivity


def test_wofe_pipeline():
    np.random.seed(0)
    shape = (40, 40)
    deposits = np.zeros(shape)
    deposits[np.random.choice(shape[0], 15), np.random.choice(shape[1], 15)] = 1
    ev1 = np.random.randint(0, 2, shape).astype(np.float32)
    ev2 = np.random.randint(0, 2, shape).astype(np.float32)
    res = wofe_pipeline({'fault': ev1, 'rock': ev2}, deposits, prior_prob=0.1)
    assert res['prediction'].shape == shape
    assert 'fault' in res['weights']
    df = wofe_table(res['weights'])
    assert 'contrast' in df.columns


def test_fuzzy_pipeline():
    shape = (20, 20)
    evidence = {
        'fault_dist': np.random.rand(*shape).astype(np.float32) * 5000,
        'age': np.random.rand(*shape).astype(np.float32) * 100,
    }
    configs = [
        {'name': 'fault_dist', 'func_type': 'linear', 'params': {'a': 0, 'b': 5000, 'increasing': False}},
        {'name': 'age', 'func_type': 'linear', 'params': {'a': 0, 'b': 100, 'increasing': False}},
    ]
    res = fuzzy_pipeline(evidence, configs, operator='gamma', gamma=0.7)
    assert res['aggregated'].shape == shape


def test_ahp_pipeline():
    criteria = ['a', 'b', 'c']
    comparisons = {'a/b': 3.0, 'a/c': 2.0, 'b/c': 0.5}
    evidence = {c: np.random.rand(20, 20).astype(np.float32) for c in criteria}
    res = ahp_pipeline(criteria, comparisons, evidence)
    assert res['consistent']
    assert res['favorability'].shape == (20, 20)
    assert len(res['weights']) == 3


def test_spatial_features():
    shape = (30, 30)
    coords = np.array([[5, 5], [15, 15], [25, 25]])
    dist = distance_to_features(coords, shape, geometry_type='points')
    assert dist.shape == shape
    dens = point_density(coords, shape, radius=3)
    assert dens.shape == shape
    buf = buffer_zone(coords, shape, radius=2, geometry_type='points')
    assert buf.shape == shape
    assert buf.sum() > 3


def test_build_spatial_feature_stack():
    shape = (20, 20)
    coords = np.array([[5, 5], [10, 10]])
    features = [
        {'name': 'dist', 'type': 'distance', 'geometry_type': 'points', 'data': coords},
        {'name': 'dens', 'type': 'density', 'geometry_type': 'points', 'data': coords, 'radius': 3},
        {'name': 'buf', 'type': 'buffer', 'geometry_type': 'points', 'data': coords, 'radius': 2},
    ]
    stack = build_spatial_feature_stack(shape, features=features)
    assert set(stack.keys()) == {'dist', 'dens', 'buf'}


def test_partial_dependence():
    np.random.seed(0)
    n = 80
    df = pd.DataFrame({
        'f1': np.random.rand(n),
        'f2': np.random.rand(n),
        'label': np.random.choice([0, 1], size=n, p=[0.7, 0.3]),
    })
    res = random_forest_prospectivity(df, ['f1', 'f2'], 'label', n_estimators=20, spatial_cv=False)
    grid, pdp = partial_dependence(res['model'], res['X_test'], ['f1', 'f2'], 'f1', n_grid=20)
    assert len(grid) == 20
    assert len(pdp) == 20

    res2 = partial_dependence_2d(res['model'], res['X_test'], ['f1', 'f2'], 'f1', 'f2', n_grid=10)
    assert res2['values'].shape == (10, 10)
