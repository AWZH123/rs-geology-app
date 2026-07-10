# -*- coding: utf-8 -*-
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import numpy as np
import pandas as pd
import pytest

from rs_geology.core.ml.prospectivity import random_forest_prospectivity, prospectivity_map


@pytest.fixture
def ml_df():
    rng = np.random.default_rng(42)
    n = 200
    x = rng.uniform(0, 100, n)
    y = rng.uniform(0, 100, n)
    f1 = rng.normal(0, 1, n)
    f2 = rng.normal(0, 1, n)
    label = ((f1 + f2) > 1.0).astype(int)
    return pd.DataFrame({
        'x': x, 'y': y,
        'f1': f1, 'f2': f2,
        'label': label,
    })


def test_random_forest(ml_df):
    result = random_forest_prospectivity(
        ml_df, feature_cols=['f1', 'f2'], label_col='label',
        coords_cols=['x', 'y'], spatial_cv=True)
    assert 'model' in result
    assert 'metrics' in result
    assert 'feature_importance' in result


def test_prospectivity_map():
    from sklearn.ensemble import RandomForestClassifier
    rng = np.random.default_rng(42)
    X = rng.normal(0, 1, (100, 2))
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    model = RandomForestClassifier(n_estimators=10, random_state=42)
    model.fit(X, y)

    feature_stack = rng.normal(0, 1, (10, 10, 2))
    pmap = prospectivity_map(model, feature_stack)
    assert pmap.shape == (10, 10)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
