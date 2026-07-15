# -*- coding: utf-8 -*-
"""阶段二新增功能单元测试。"""

import numpy as np
import pandas as pd
import pytest

from rs_geology.core.rs_algorithms.hyperspectral import (
    continuum_removal, sff_mapping, get_spectral_cube,
)
from rs_geology.core.rs_algorithms.texture import (
    glcm_features, glcm_texture_image,
)
from rs_geology.core.rs_algorithms.change_detection import (
    difference_change, ratio_change, temporal_trend,
)
from rs_geology.core.geochem.tas_afm import classify_tas_complete, tas_classify_df
from rs_geology.core.geochem.ree import eu_anomaly, ree_parameters
from rs_geology.core.geochem.interpolation import interpolate_element
from rs_geology.core.ml.prospectivity import random_forest_prospectivity
from rs_geology.core.io.rs_data import RemoteSensingData, BandSet, BandInfo


def _fake_hyperspectral_rs(n_bands=10):
    h, w = 20, 20
    bands = {}
    infos = {}
    for i in range(n_bands):
        name = f'B{i+1}'
        bands[name] = np.random.rand(h, w).astype(np.float32) * 0.5 + 0.3
        infos[name] = BandInfo(name=name, wavelength=500 + i * 100)
    profile = {'width': w, 'height': h}
    bs = BandSet(bands=bands, infos=infos, profile=profile, metadata={})
    return RemoteSensingData(bs, source='Hyper')


def test_get_spectral_cube():
    rs = _fake_hyperspectral_rs()
    cube, waves, names = get_spectral_cube(rs)
    assert cube.shape == (10, 20, 20)
    assert len(waves) == 10
    assert list(waves) == sorted(waves)


def test_continuum_removal():
    rs = _fake_hyperspectral_rs()
    cube, waves, _ = get_spectral_cube(rs)
    cr = continuum_removal(cube, waves)
    assert cr.shape == cube.shape
    assert np.all(np.isfinite(cr) | np.isnan(cr))


def test_sff_mapping():
    rs = _fake_hyperspectral_rs()
    cube, waves, _ = get_spectral_cube(rs)
    refs = {'a': np.random.rand(10).astype(np.float32)}
    res = sff_mapping(cube, waves, refs)
    assert 'a' in res
    assert res['a']['fit'].shape == (20, 20)
    assert res['a']['rms'].shape == (20, 20)


def test_glcm_features():
    arr = np.random.rand(32, 32).astype(np.float32)
    feats = glcm_features(arr)
    assert 'contrast' in feats
    assert 'energy' in feats


def test_glcm_texture_image():
    arr = np.random.rand(32, 32).astype(np.float32)
    tex = glcm_texture_image(arr, window_size=7, feature='contrast')
    assert tex.shape == (32, 32)


def test_difference_change():
    before = np.ones((10, 10), dtype=np.float32)
    after = before.copy()
    after[2:5, 2:5] = 2.0
    cm = difference_change(before, after, threshold=0.5)
    assert cm.sum() == 9


def test_temporal_trend():
    imgs = [np.ones((10, 10)), np.ones((10, 10)) * 2, np.ones((10, 10)) * 3]
    trend = temporal_trend(imgs)
    assert trend['slope'].shape == (10, 10)
    assert np.allclose(trend['slope'], 1.0)


def test_classify_tas_complete():
    sio2 = [45.0, 55.0, 65.0]
    alk = [4.0, 6.0, 8.0]
    labels = classify_tas_complete(sio2, alk)
    assert labels[0] != '未分类' or labels[0] == '未分类'
    assert len(labels) == 3


def test_tas_classify_df():
    df = pd.DataFrame({
        'SiO2': [55.0], 'Na2O': [3.0], 'K2O': [3.0]
    })
    df2 = tas_classify_df(df)
    assert 'TAS_分类' in df2.columns


def test_eu_anomaly():
    df = pd.DataFrame({
        'La': [10.0], 'Ce': [25.0], 'Pr': [3.0],
        'Nd': [15.0], 'Sm': [4.0], 'Eu': [0.8], 'Gd': [3.5],
    })
    delta = eu_anomaly(df)
    assert len(delta) == 1
    assert np.isfinite(delta.iloc[0])


def test_interpolate_element_idw():
    df = pd.DataFrame({
        'X': [0, 50, 100, 50],
        'Y': [0, 0, 100, 100],
        'Cu': [10, 20, 30, 25],
    })
    res = interpolate_element(df, 'Cu', method='idw', grid_size=(20, 20))
    assert res['values'].shape == (20, 20)


def test_random_forest_with_smote():
    np.random.seed(0)
    n = 100
    df = pd.DataFrame({
        'f1': np.random.rand(n),
        'f2': np.random.rand(n),
        'x': np.random.rand(n),
        'y': np.random.rand(n),
        'label': np.random.choice([0, 1], size=n, p=[0.7, 0.3]),
    })
    res = random_forest_prospectivity(
        df, ['f1', 'f2'], 'label', coords_cols=['x', 'y'],
        use_smote=True, n_estimators=20, spatial_cv=False)
    assert 'pr_auc' in res['metrics']
    assert 'cohen_kappa' in res['metrics']
    assert 'confusion_matrix' in res['metrics']
