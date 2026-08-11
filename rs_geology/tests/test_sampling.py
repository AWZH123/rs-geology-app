# -*- coding: utf-8 -*-
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from rs_geology.core.ml.sampling import (
    sample_negative_points, geo_coords_to_pixels, sampling_summary,
    nearest_min_distances, plot_sampling,
)
from rs_geology.core.evidence import UnifiedGrid


def _grid():
    return UnifiedGrid.from_bounds((0.0, 0.0, 1.0, 1.0), 0.01, 'EPSG:4326')


def test_geo_to_pixels():
    grid = _grid()
    aff = grid.transform()
    # 像素中心 (5,5) 反算回坐标再转像素应接近
    x, y = aff * (5.5, 5.5)
    px = geo_coords_to_pixels(np.array([[x, y]]), grid)
    assert abs(px[0, 0] - 5.0) < 1e-6
    assert abs(px[0, 1] - 5.0) < 1e-6


def test_background_excludes_positives():
    pos = np.array([[15, 15], [5, 5]])
    neg = sample_negative_points(pos, (30, 30), n_neg=50, strategy='background',
                                 exclude_radius=3.0, rng=np.random.default_rng(0))
    assert len(neg) == 50
    d = nearest_min_distances(neg, pos)['min']
    assert d > 3.0  # 缓冲区生效


def test_decluster_distinct():
    pos = np.array([[15, 15]])
    neg = sample_negative_points(pos, (60, 60), n_neg=20, strategy='decluster',
                                 exclude_radius=2.0, decluster_k=20,
                                 rng=np.random.default_rng(1))
    # 簇心去重后数量不超过 20，且彼此不重合
    assert len(neg) <= 20
    assert len(neg) == len({tuple(r) for r in neg})


def test_geological_disadvantage_runs():
    pos = np.array([[15, 15]])
    low = np.full((30, 30), 0.2)
    low[0:5, 0:5] = 0.9  # 高「不利」权重区
    neg = sample_negative_points(pos, (30, 30), n_neg=30, strategy='geological_disadvantage',
                                 low_evidence_map=low, rng=np.random.default_rng(2))
    assert len(neg) == 30


def test_summary_and_plot():
    pos = np.array([[15, 15]])
    neg = sample_negative_points(pos, (30, 30), n_neg=40, strategy='background',
                                 exclude_radius=3.0, rng=np.random.default_rng(3))
    s = sampling_summary(pos, neg, (30, 30))
    assert s['n_neg'] == 40 and s['n_pos'] == 1
    assert s['neg_min_dist_to_pos'] > 3.0
    fig = plot_sampling(pos, neg, (30, 30))
    import matplotlib.figure
    assert isinstance(fig, matplotlib.figure.Figure)
    plt.close(fig)
