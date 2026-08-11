# -*- coding: utf-8 -*-
import os
import tempfile

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from rs_geology.core.ml.targeting import (
    extract_targets, rank_targets, targets_to_csv, plot_targets,
)
from rs_geology.core.evidence import UnifiedGrid


def _prob():
    prob = np.full((30, 30), 0.2)
    prob[3:8, 3:8] = 0.9       # 大块 25 像元
    prob[20:24, 20:24] = 0.95  # 小块 16 像元
    return prob


def _grid():
    return UnifiedGrid.from_bounds((0.0, 0.0, 1.0, 1.0), 0.01, 'EPSG:4326')


def test_extract_no_grid():
    targets = extract_targets(_prob(), threshold=0.7, min_area_px=5)
    assert len(targets) == 2
    for t in targets:
        assert t['area_km2'] is None
        assert 'cx_px' in t and 'cy_px' in t


def test_extract_with_grid_area():
    grid = _grid()
    targets = extract_targets(_prob(), grid=grid, threshold=0.7, min_area_px=5)
    assert len(targets) == 2
    for t in targets:
        assert t['area_km2'] is not None and t['area_km2'] > 0


def test_min_area_filter():
    targets = extract_targets(_prob(), threshold=0.7, min_area_px=20)
    assert len(targets) == 1  # 只有大块保留


def test_rank():
    targets = extract_targets(_prob(), threshold=0.7, min_area_px=5)
    ranked = rank_targets(targets, method='mean_prob')
    assert ranked[0]['rank'] == 1
    # 小块均值概率更高，应排第一
    assert ranked[0]['mean_prob'] >= ranked[1]['mean_prob']


def test_csv_roundtrip():
    targets = extract_targets(_prob(), threshold=0.7, min_area_px=5)
    targets = rank_targets(targets)
    path = os.path.join(tempfile.gettempdir(), 'targets_test.csv')
    targets_to_csv(targets, path)
    with open(path, encoding='utf-8') as f:
        lines = f.read().splitlines()
    assert lines[0].startswith('rank')
    assert len(lines) == len(targets) + 1
    os.remove(path)


def test_plot_returns_figure():
    targets = extract_targets(_prob(), threshold=0.7, min_area_px=5)
    targets = rank_targets(targets)
    fig = plot_targets(_prob(), targets, threshold=0.7)
    import matplotlib.figure
    assert isinstance(fig, matplotlib.figure.Figure)
    plt.close(fig)
