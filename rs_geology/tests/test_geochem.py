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
    ca_multifractal_threshold,
    ca_multifractal_classify,
    robust_threshold,
    contrast_threshold,
    r_type_factor_analysis,
    r_type_cluster,
    pathfinder_combinations,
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


def test_ca_multifractal_threshold():
    rng = np.random.default_rng(7)
    # 构造三段结构（背景 / 过渡 / 异常）以检验断点识别
    n = 400
    base = rng.lognormal(2.0, 0.35, n)
    mask = rng.random(n) < 0.08
    base = base.copy()
    base[mask] *= rng.uniform(6, 25, size=mask.sum())
    breaks = ca_multifractal_threshold(base, n_breaks=2)
    assert breaks.shape == (2,)
    assert np.all(np.isfinite(breaks))
    assert breaks[0] < breaks[1]
    # 异常下限（最高断点）应明显高于背景中位数
    assert breaks[-1] > np.median(base)


def test_ca_multifractal_classify():
    rng = np.random.default_rng(11)
    n = 400
    vals = rng.lognormal(2.0, 0.35, n)
    mask = rng.random(n) < 0.08
    vals = vals.copy()
    vals[mask] *= rng.uniform(6, 25, size=mask.sum())
    res = ca_multifractal_classify(vals, n_breaks=2)
    assert set(np.unique(res['classes']).tolist()) <= {0, 1, 2}
    # 三类计数之和 = 有效样本数
    assert int(res['counts'].sum()) == int((np.isfinite(vals) & (vals > 0)).sum())
    assert len(res['slopes']) == 3  # n_breaks+1 段


def test_anomaly_threshold_methods():
    rng = np.random.default_rng(3)
    vals = rng.lognormal(2.0, 0.4, 300)
    for m in ('mean_std', 'percentile', 'fractal', 'ca', 'robust', 'contrast'):
        t = anomaly_threshold(vals, method=m)
        assert np.isfinite(t)
    # ca 与 fractal 应返回有限且合理的下限
    assert anomaly_threshold(vals, method='ca') > 0
    assert anomaly_threshold(vals, method='robust') > 0


def test_robust_and_contrast_thresholds():
    rng = np.random.default_rng(5)
    vals = rng.lognormal(2.0, 0.4, 300)
    r = robust_threshold(vals)
    c = contrast_threshold(vals)
    assert np.isfinite(r) and r > 0
    assert np.isfinite(c) and c > 0
    # 衬值法以中位数为背景，1.5× 中位数
    assert abs(c - np.median(vals) * 1.5) < 1e-6


def test_r_type_factor_analysis(geochem_df):
    cols = ['La', 'Ce', 'Nd', 'Sm', 'Eu', 'Gd', 'Yb', 'Rb', 'Sr']
    res = r_type_factor_analysis(geochem_df, cols)
    assert res['n_factors'] >= 2
    assert res['loadings'].shape[0] == len(cols)
    assert 'factor_elements' in res
    assert 0 < res['cum_ratio'][-1] <= 1.0 + 1e-9
    # 载荷矩阵行/列数一致
    assert res['loadings'].shape[1] == res['n_factors']


def test_r_type_cluster(geochem_df):
    cols = ['La', 'Ce', 'Nd', 'Sm', 'Eu', 'Gd', 'Yb', 'Rb', 'Sr']
    res = r_type_cluster(geochem_df, cols, n_clusters=3)
    # 修复后的 hierarchical_cluster 必须可用，且每个元素都有簇标签
    assert set(res['cluster_labels'].keys()) == set(cols)
    assert len(res['clusters']) == 3


def test_pathfinder_combinations(geochem_df):
    cols = ['La', 'Ce', 'Nd', 'Sm', 'Eu', 'Gd', 'Yb', 'Rb', 'Sr']
    res = pathfinder_combinations(geochem_df, cols)
    assert 'factor_analysis' in res
    assert 'cluster' in res
    assert 'combinations' in res


def test_ca_multifractal_nan_alignment():
    rng = np.random.default_rng(9)
    n = 200
    vals = rng.lognormal(2.0, 0.4, n)
    mask = rng.random(n) < 0.08
    vals = vals.copy()
    vals[mask] *= rng.uniform(6, 25, size=mask.sum())
    mixed = vals.astype(float)
    mixed[::7] = np.nan  # 注入 NaN，模拟原始数据含空值
    res = ca_multifractal_classify(mixed)
    # 输出与输入等形，NaN 位置标记为 -1
    assert res['classes'].shape == mixed.shape
    assert np.all(res['classes'][np.isnan(mixed)] == -1)
    # 有效位置为 0/1/2
    valid = ~np.isnan(mixed)
    assert set(np.unique(res['classes'][valid]).tolist()) <= {0, 1, 2}


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
