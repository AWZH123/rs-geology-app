# -*- coding: utf-8 -*-
"""阶段一新增功能单元测试：云掩膜、配准、ROI、剖面线。"""

import numpy as np
import pytest

from rs_geology.core.preprocessing.cloud_mask import (
    landsat_qa_mask,
    sentinel2_scl_mask,
    apply_mask,
    cloud_mask_summary,
)
from rs_geology.core.preprocessing.registration import (
    unify_bands_resolution,
    build_common_profile,
)
from rs_geology.core.rs_algorithms.band_math import sample_line_profile
from rs_geology.gui.widgets.image_canvas import ROI
from rs_geology.core.io.rs_data import RemoteSensingData, BandSet, BandInfo
from rasterio import Affine
from rasterio.crs import CRS


def _fake_rs(shape=(50, 60)):
    h, w = shape
    bands = {
        'B2': np.random.rand(h, w).astype(np.float32),
        'B3': np.random.rand(h, w).astype(np.float32),
    }
    infos = {k: BandInfo(name=k) for k in bands}
    profile = {
        'driver': 'GTiff',
        'dtype': 'float32',
        'count': 1,
        'width': w,
        'height': h,
        'crs': CRS.from_epsg(32650),
        'transform': Affine.identity() * Affine.scale(10, -10),
    }
    bs = BandSet(bands=bands, infos=infos, profile=profile, metadata={})
    return RemoteSensingData(bs, source='Test')


def test_landsat_qa_mask():
    qa = np.zeros((10, 10), dtype=np.uint16)
    qa[2:5, 2:5] |= (1 << 3)  # cloud
    qa[6:8, 6:8] |= (1 << 4)  # shadow
    mask = landsat_qa_mask(qa)
    assert mask.shape == (10, 10)
    assert (~mask[2:5, 2:5]).all()
    assert (~mask[6:8, 6:8]).all()
    assert mask[0, 0]


def test_sentinel2_scl_mask():
    scl = np.full((10, 10), 5, dtype=np.uint8)  # BARE_SOIL
    scl[2:5, 2:5] = 9  # HIGH_CLOUD
    scl[6:8, 6:8] = 4  # VEGETATION
    mask = sentinel2_scl_mask(scl)
    assert (~mask[2:5, 2:5]).all()
    assert mask[6:8, 6:8].all()


def test_cloud_mask_summary():
    mask = np.array([[True, False], [False, False]])
    s = cloud_mask_summary(mask)
    assert s['total_pixels'] == 4
    assert s['clear_pixels'] == 1
    assert s['masked_pixels'] == 3


def test_apply_mask_to_rs():
    rs = _fake_rs()
    mask = np.ones(rs.shape, dtype=bool)
    mask[0, 0] = False
    new_rs = apply_mask(rs, mask, mask_value=np.nan)
    assert new_rs.shape == rs.shape
    assert np.isnan(new_rs.bands['B2'][0, 0])


def test_unify_bands_resolution():
    rs = _fake_rs()
    new_rs = unify_bands_resolution(rs)
    assert new_rs.shape == rs.shape
    assert set(new_rs.names) == set(rs.names)
    assert 'unify_resolution' in [h['name'] for h in new_rs.metadata['correction_history']]


def test_roi_rectangle_mask():
    roi = ROI('rectangle', (5, 5, 15, 15), 'rect')
    mask = roi.create_mask((20, 20))
    assert mask.sum() == 10 * 10
    assert mask[5:15, 5:15].all()


def test_roi_polygon_mask():
    roi = ROI('polygon', [(5, 5), (15, 5), (15, 15), (5, 15)], 'poly')
    mask = roi.create_mask((20, 20))
    assert mask.sum() > 80  # 近似 10x10


def test_sample_line_profile():
    arr = np.arange(10000).reshape(100, 100).astype(np.float32)
    prof = sample_line_profile(arr, (0, 0), (9, 9))
    assert len(prof['distance']) == len(prof['values'])
    assert prof['values'][0] == arr[0, 0]
    assert prof['values'][-1] == arr[9, 9]
