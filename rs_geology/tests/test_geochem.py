# -*- coding: utf-8 -*-
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import numpy as np
import pandas as pd
import pytest

from rs_geology.core.geochem.grade import grade_analysis
from rs_geology.core.geochem.harker import harker_diagram, afm_diagram
from rs_geology.core.geochem.ree import ree_pattern, ree_parameters
from rs_geology.core.geochem.spider import spider_diagram
from rs_geology.core.geochem.garnet import garnet_triangle_plot
from rs_geology.core.geochem.tas_afm import tas_diagram
from rs_geology.core.geochem.cipw import cipw_norm, saturation_index
from rs_geology.core.geochem.tectonic import (
    nb_y_discrimination,
    rb_yb_ta_discrimination,
    ta_yb_discrimination,
)
from rs_geology.core.geochem.anomaly import (
    anomaly_threshold,
    element_anomaly_stats,
    enrichment_factor,
    correlation_matrix,
)


@pytest.fixture
def geochem_df():
    rng = np.random.default_rng(42)
    n = 50
    return pd.DataFrame({
        'SiO2': rng.uniform(45, 75, n),
        'Al2O3': rng.uniform(12, 18, n),
        'Fe2O3': rng.uniform(2, 8, n),
        'MgO': rng.uniform(1, 6, n),
        'CaO': rng.uniform(2, 10, n),
        'Na2O': rng.uniform(2, 5, n),
        'K2O': rng.uniform(1, 4, n),
        'FeO': rng.uniform(2, 6, n),
        'La': rng.uniform(10, 50, n),
        'Ce': rng.uniform(20, 100, n),
        'Nd': rng.uniform(10, 50, n),
        'Sm': rng.uniform(2, 10, n),
        'Eu': rng.uniform(0.5, 3, n),
        'Gd': rng.uniform(2, 10, n),
        'Yb': rng.uniform(1, 5, n),
        'Rb': rng.uniform(20, 100, n),
        'Sr': rng.uniform(100, 500, n),
        'grade_Au': rng.exponential(1.5, n),
    })


def test_grade_analysis(geochem_df):
    stats = grade_analysis(geochem_df, 'grade_Au')
    assert 'mean' in stats
    assert stats['count'] > 0


def test_harker(geochem_df):
    result = harker_diagram(geochem_df, x_col='SiO2')
    assert 'y_series' in result
    assert len(result['y_series']) > 0


def test_afm(geochem_df):
    result = afm_diagram(geochem_df)
    assert 'F' in result and 'M' in result and 'A' in result


def test_ree_pattern(geochem_df):
    result = ree_pattern(geochem_df)
    assert 'normalized' in result
    assert result['standard'] == 'Boynton 1984'


def test_ree_parameters(geochem_df):
    params = ree_parameters(geochem_df)
    assert 'SigmaREE' in params
    assert 'delta_Eu' in params


def test_spider(geochem_df):
    result = spider_diagram(geochem_df)
    assert 'normalized' in result


def test_garnet(geochem_df):
    result = garnet_triangle_plot(geochem_df, feo_col='FeO', mgo_col='MgO', cao_col='CaO')
    assert 'Alm' in result


def test_tas(geochem_df):
    result = tas_diagram(geochem_df)
    assert 'SiO2' in result


def test_cipw_norm(geochem_df):
    result = cipw_norm(geochem_df)
    assert 'q' in result.columns or 'or' in result.columns
    assert not result.isna().all().all()


def test_saturation_index(geochem_df):
    si = saturation_index(geochem_df)
    assert 'DI' in si.columns
    assert len(si) == len(geochem_df)


def test_nb_y_discrimination(geochem_df):
    result = nb_y_discrimination(geochem_df)
    assert 'Nb' in result and 'Y' in result
    assert len(result['labels']) == result['Nb'].shape[0]


def test_rb_yb_ta_discrimination(geochem_df):
    # 构造满足三列的测试数据
    df = geochem_df.copy()
    df['Ta'] = geochem_df['Rb'] * 0.05
    result = rb_yb_ta_discrimination(df)
    assert 'Rb' in result and 'Yb_Ta' in result


def test_ta_yb_discrimination(geochem_df):
    df = geochem_df.copy()
    df['Ta'] = geochem_df['Rb'] * 0.05
    result = ta_yb_discrimination(df)
    assert 'Ta' in result and 'Yb' in result


def test_anomaly_threshold(geochem_df):
    vals = geochem_df['grade_Au'].values
    t = anomaly_threshold(vals, method='mean_std', n_std=2.0)
    assert np.isfinite(t)
    t2 = anomaly_threshold(vals, method='percentile', percentile=95.0)
    assert np.isfinite(t2)


def test_element_anomaly_stats(geochem_df):
    stats = element_anomaly_stats(geochem_df, ['grade_Au', 'La'])
    assert 'element' in stats.columns
    assert set(stats['element'].tolist()) == {'grade_Au', 'La'}


def test_enrichment_factor(geochem_df):
    ef = enrichment_factor(geochem_df, ['La', 'Ce'], normalize_col='Al2O3')
    assert 'EF_La' in ef.columns
    assert 'EF_Ce' in ef.columns


def test_correlation_matrix(geochem_df):
    corr = correlation_matrix(geochem_df, ['La', 'Ce', 'Nd'])
    assert corr.shape == (3, 3)
    assert np.allclose(np.diag(corr.values), 1.0)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
