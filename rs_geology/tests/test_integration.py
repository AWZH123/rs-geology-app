# -*- coding: utf-8 -*-
"""集成测试：用模拟数据跑通完整工作流。"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import numpy as np
import pandas as pd
import pytest

from rs_geology.core.io.rs_data import RemoteSensingData
from rs_geology.core.rs_algorithms.composites import rgb_composite, false_color_composite
from rs_geology.core.rs_algorithms.indices import compute_index
from rs_geology.core.rs_algorithms.pca_crosta import pca_transform, crosta_pca
from rs_geology.core.rs_algorithms.sam import ppi_endmembers, spectral_angle_mapper
from rs_geology.core.rs_algorithms.alteration import comprehensive_alteration
from rs_geology.core.rs_algorithms.lineament import lineament_extraction
from rs_geology.core.geochem.ree import ree_pattern, ree_parameters
from rs_geology.core.ml.prospectivity import random_forest_prospectivity


def test_full_workflow():
    # 1. 加载模拟数据
    rs = RemoteSensingData.from_simulated(size=128)
    assert rs.shape == (128, 128)

    # 2. 彩色合成
    rgb = rgb_composite(rs, 'B4', 'B3', 'B2')
    assert rgb.shape == (128, 128, 3)
    false_rgb = false_color_composite(rs)
    assert false_rgb.shape == (128, 128, 3)

    # 3. 地质指数
    ndvi = compute_index(rs, 'ndvi')
    iron = compute_index(rs, 'iron_oxide_1')
    hydroxyl = compute_index(rs, 'hydroxyl_clay')
    assert ndvi.shape == rs.shape

    # 4. PCA
    pc, info = pca_transform(rs, band_names=rs.names)
    assert pc.shape[0] == len(rs.names)
    assert abs(info['explained_variance_ratio'].sum() - 1.0) < 1e-6

    # 5. Crosta
    score, cinfo = crosta_pca(rs, target_band_names=rs.names)
    assert score.shape == rs.shape

    # 6. SAM
    endmembers, _ = ppi_endmembers(rs, n_endmembers=3, band_names=rs.names)
    angle = spectral_angle_mapper(rs, endmembers[0], band_names=rs.names)
    assert angle.shape == rs.shape

    # 7. 综合蚀变
    iron_levels, hydroxyl_levels, combined = comprehensive_alteration(rs)
    assert combined.shape == rs.shape

    # 8. 线性构造
    skeleton = lineament_extraction(rs, band='B6')
    assert skeleton.shape == rs.shape

    # 9. 地球化学
    rng = np.random.default_rng(42)
    df = pd.DataFrame({
        'SiO2': rng.uniform(45, 75, 30),
        'MgO': rng.uniform(1, 6, 30),
        'Na2O': rng.uniform(2, 5, 30),
        'K2O': rng.uniform(1, 4, 30),
        'La': rng.uniform(10, 50, 30),
        'Ce': rng.uniform(20, 100, 30),
        'Eu': rng.uniform(0.5, 3, 30),
        'Yb': rng.uniform(1, 5, 30),
        'f1': rng.normal(0, 1, 30),
        'f2': rng.normal(0, 1, 30),
        'label': (rng.normal(0, 1, 30) > 0).astype(int),
    })
    ree_result = ree_pattern(df)
    assert ree_result['normalized'].shape[0] == 30
    params = ree_parameters(df)
    assert 'SigmaREE' in params

    # 10. 成矿预测
    ml_result = random_forest_prospectivity(
        df, feature_cols=['f1', 'f2'], label_col='label')
    assert ml_result['metrics']['accuracy'] >= 0


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
