# -*- coding: utf-8 -*-
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import numpy as np
import pytest

from rs_geology.core.io.rs_data import RemoteSensingData
from rs_geology.core.preprocessing.radiometric import toa_reflectance_landsat, apply_landsat_toa, dos_atmospheric_correction
from rs_geology.core.preprocessing.resample import resample_to_shape
from rs_geology.core.preprocessing.block import block_windows, read_blocks
from rs_geology.core.preprocessing.clip import subset_by_window
from rs_geology.core.preprocessing import filters
from rs_geology.core.preprocessing.cloud_mask import landsat_qa_mask, sentinel2_scl_mask, apply_mask


@pytest.fixture
def rs():
    return RemoteSensingData.from_simulated(size=64)


def test_toa_reflectance_landsat():
    data = np.ones((10, 10), dtype=np.float32) * 100
    result = toa_reflectance_landsat(data, band_number=1, mult=0.0001, add=0.1)
    assert result.shape == data.shape
    assert np.isfinite(result).all()


def test_dos_atmospheric_correction(rs):
    corrected = dos_atmospheric_correction(rs, dark_pixel_pct=1.0)
    assert corrected.shape == rs.shape
    assert 'B2' in corrected.names


def test_resample_to_shape(rs):
    arr = rs.require_band('B2')
    target = (32, 32)
    result = resample_to_shape(arr, target)
    assert result.shape == target


def test_block_windows():
    windows = list(block_windows((100, 100), block_size=32))
    assert len(windows) > 0
    for row_start, row_end, col_start, col_end in windows:
        assert row_end <= 100
        assert col_end <= 100


def test_read_blocks(rs):
    blocks = list(read_blocks(rs, block_size=32))
    assert len(blocks) > 0
    for window, block in blocks:
        assert block.shape[0] == len(rs.names)
        assert block.shape[1] <= 32
        assert block.shape[2] <= 32


def test_subset_by_window(rs):
    h, w = rs.shape
    window = (10, h - 10, 10, w - 10)
    subset = subset_by_window(rs, window)
    assert subset.shape == (h - 20, w - 20)
    assert 'B2' in subset.names


def test_filters(rs):
    band = rs.require_band('B2')
    for func in [filters.gaussian_filter, filters.median_filter, filters.mean_filter, filters.sobel_filter]:
        result = func(band)
        assert result.shape == band.shape
        assert np.isfinite(result).all()


def test_apply_to_all_bands(rs):
    filtered = filters.apply_to_all_bands(rs, filters.gaussian_filter, sigma=1.0)
    assert filtered.shape == rs.shape
    assert 'B2' in filtered.names


def test_landsat_qa_mask():
    qa = np.zeros((10, 10), dtype=np.uint16)
    qa[0, 0] = 1 << 3  # cloud
    qa[1, 1] = 1 << 4  # cloud shadow
    mask = landsat_qa_mask(qa)
    assert mask[0, 0] == False
    assert mask[1, 1] == False
    assert mask[2, 2] == True


def test_sentinel2_scl_mask():
    scl = np.full((10, 10), 4, dtype=np.uint8)
    scl[0, 0] = 9  # high cloud
    mask = sentinel2_scl_mask(scl)
    assert mask[0, 0] == False
    assert mask[1, 1] == True


def test_apply_mask(rs):
    mask = np.ones(rs.shape, dtype=bool)
    mask[0:5, 0:5] = False
    masked = apply_mask(rs, mask)
    assert masked.shape == rs.shape
    assert np.isnan(masked.require_band('B2')[0, 0])
    assert np.isfinite(masked.require_band('B2')[10, 10])


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
