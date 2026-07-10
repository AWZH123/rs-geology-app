# -*- coding: utf-8 -*-
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import numpy as np
import pytest

from rs_geology.core.io.rs_data import RemoteSensingData
from rs_geology.core.rs_algorithms.indices import IndexLibrary, compute_index
from rs_geology.core.rs_algorithms.band_math import safe_eval_expr
from rs_geology.core.rs_algorithms.composites import rgb_composite
from rs_geology.core.rs_algorithms.pca_crosta import pca_transform, mnf_transform, crosta_pca
from rs_geology.core.rs_algorithms.sam import spectral_angle_mapper, ppi_endmembers
from rs_geology.core.rs_algorithms.ndvi import compute_ndvi
from rs_geology.core.rs_algorithms.lineament import lineament_extraction, extract_line_segments
from rs_geology.core.rs_algorithms.alteration import anomaly_levels, comprehensive_alteration


@pytest.fixture
def rs():
    return RemoteSensingData.from_simulated(size=64)


def test_bandset_shape(rs):
    assert rs.shape == (64, 64)
    assert 'B2' in rs.names
    assert len(rs.names) == 6


def test_index_library():
    indices = IndexLibrary.list_indices('Landsat 8/9 OLI')
    assert len(indices) > 0
    expr = IndexLibrary.get_expr('ndvi')
    assert 'B5' in expr and 'B4' in expr


def test_register_index(rs):
    IndexLibrary.register_index(
        'custom_test', '(B5 - B4) / (B5 + B4 + 1e-9)',
        name_cn='自定义测试指数', applicable=['Landsat 8/9 OLI'])
    assert 'custom_test' in [k for k, _, _ in IndexLibrary.list_indices()]
    result = compute_index(rs, 'custom_test')
    assert result.shape == rs.shape
    IndexLibrary.unregister_index('custom_test')


def test_compute_ndvi(rs):
    ndvi = compute_ndvi(rs)
    assert ndvi.shape == rs.shape
    assert np.isfinite(ndvi).any()


def test_safe_eval_expr(rs):
    result = safe_eval_expr(rs, '(B5 - B4) / (B5 + B4 + 1e-9)')
    assert result.shape == rs.shape
    assert np.isfinite(result).any()


def test_rgb_composite(rs):
    rgb = rgb_composite(rs, 'B6', 'B5', 'B4')
    assert rgb.shape == (64, 64, 3)
    assert rgb.min() >= 0 and rgb.max() <= 1


def test_pca(rs):
    pc_image, info = pca_transform(rs, band_names=['B2', 'B3', 'B4', 'B5', 'B6', 'B7'])
    assert pc_image.shape[0] == 6
    assert pc_image.shape[1:] == rs.shape
    assert 'eigenvalues' in info
    assert abs(info['explained_variance_ratio'].sum() - 1.0) < 1e-6


def test_mnf(rs):
    pc_image, info = mnf_transform(rs, band_names=['B2', 'B3', 'B4', 'B5', 'B6', 'B7'])
    assert pc_image.shape[0] == 6
    assert info['method'] == 'MNF'


def test_crosta(rs):
    score, info = crosta_pca(rs, target_band_names=['B2', 'B3', 'B4', 'B5', 'B6', 'B7'])
    assert score.shape == rs.shape
    assert 'hydroxyl_pc_idx' in info


def test_sam(rs):
    endmember = np.array([0.2, 0.25, 0.3, 0.35, 0.4, 0.35], dtype=np.float32)
    angle = spectral_angle_mapper(rs, endmember, band_names=rs.names)
    assert angle.shape == rs.shape
    assert np.all(np.nan_to_num(angle) >= 0)


def test_ppi_endmembers(rs):
    endmembers, idx = ppi_endmembers(rs, n_endmembers=3, band_names=rs.names)
    assert endmembers.shape == (3, 6)


def test_lineament(rs):
    skeleton = lineament_extraction(rs, band='B6', method='canny')
    assert skeleton.shape == rs.shape
    assert skeleton.dtype == np.uint8


def test_alteration(rs):
    iron, hydroxyl, combined = comprehensive_alteration(rs)
    assert iron.shape == rs.shape
    assert hydroxyl.shape == rs.shape
    assert combined.shape == rs.shape


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
