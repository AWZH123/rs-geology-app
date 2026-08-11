# -*- coding: utf-8 -*-
"""规范成图核心测试（不依赖 GUI）。"""

import os
import sys
import tempfile

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# 确保项目根在 sys.path
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from rs_geology.core.evidence import UnifiedGrid
from rs_geology.core.mapping.cartography import (
    make_prospectivity_map,
    make_publication_prospectivity,
    annotate_targets,
    add_target_legend,
    make_alteration_composite,
    make_evidence_overview,
    save_figure_png,
)


def _geo_grid():
    return UnifiedGrid.from_bounds(bounds=(0.0, 0.0, 1.0, 1.0),
                                   resolution=0.01, crs='EPSG:4326')


def _proj_grid():
    return UnifiedGrid.from_bounds(bounds=(400000.0, 3000000.0, 401000.0, 3001000.0),
                                   resolution=100.0, crs='EPSG:32650')


def _prob(shape=(100, 100)):
    rng = np.random.default_rng(0)
    p = rng.random(shape).astype(np.float64)
    p[0, 0] = np.nan  # NoData
    return p


def test_prospectivity_map_basic():
    fig = make_prospectivity_map(_prob(), grid=_geo_grid(), title='测试有利度图')
    # 主图 + colorbar 轴
    assert len(fig.axes) >= 2
    assert isinstance(fig, matplotlib.figure.Figure)
    # 关轴后仍保留 colorbar
    save_figure_png(fig, os.path.join(tempfile.gettempdir(), '_t_prob.png'))


def test_prospectivity_map_with_deposits():
    grid = _geo_grid()
    pts = np.array([[0.5, 0.5], [0.2, 0.8]])
    fig = make_prospectivity_map(_prob(), grid=grid, deposit_points=pts)
    # 矿点应落在图内（装饰不抛错即可）
    assert len(fig.axes) >= 2


def test_prospectivity_map_geographic_scale_bar():
    # 地理 CRS：比例尺应换算为 km 量级，不抛错
    fig = make_prospectivity_map(_prob(), grid=_geo_grid())
    assert len(fig.axes) >= 2


def test_prospectivity_map_projected_scale_bar():
    # 投影 CRS：比例尺按米
    fig = make_prospectivity_map(_prob(), grid=_proj_grid())
    assert len(fig.axes) >= 2


def test_alteration_composite_requires_three():
    import pytest
    with pytest.raises(ValueError):
        make_alteration_composite(None, None, None)


def test_alteration_composite_ok():
    rng = np.random.default_rng(1)
    r = rng.random((80, 80))
    g = rng.random((80, 80))
    b = rng.random((80, 80))
    fig = make_alteration_composite(r, g, b, grid=_geo_grid())
    assert len(fig.axes) >= 1


def test_evidence_overview_grid():
    rng = np.random.default_rng(2)
    layers = {f"layer_{i}": rng.random((60, 60)) for i in range(5)}
    fig = make_evidence_overview(layers, grid=_geo_grid(), ncols=3)
    # 5 子图 + 可能的 colorbar 轴
    assert len(fig.axes) >= 5


def test_evidence_overview_empty_raises():
    import pytest
    with pytest.raises(ValueError):
        make_evidence_overview({})


def test_prospectivity_map_overlay():
    # overlay 不抛错
    fig = make_prospectivity_map(_prob(), grid=_geo_grid(),
                                 overlay=_prob() > 0.8)
    assert len(fig.axes) >= 2


def _targets(n=2):
    rng = np.random.default_rng(7)
    ts = []
    for i in range(n):
        ts.append({'id': f'T{i+1}', 'rank': i + 1,
                   'cx': float(rng.uniform(0.3, 0.7)),
                   'cy': float(rng.uniform(0.3, 0.7))})
    return ts


def test_annotate_and_legend_no_grid():
    # 无 grid 时 cx/cy 视为像素坐标，不应抛错
    fig, ax = plt.subplots()
    ts = _targets()
    annotate_targets(ax, ts, grid=None)
    add_target_legend(ax, ts)
    # 至少画了 2 个靶区圆点 + 1 个图例
    assert len(ax.lines) >= len(ts)
    assert ax.get_legend() is not None
    plt.close(fig)


def test_annotate_empty_noop():
    fig, ax = plt.subplots()
    annotate_targets(ax, [], grid=None)
    add_target_legend(ax, [])
    assert ax.get_legend() is None
    plt.close(fig)


def test_publication_prospectivity_two_axes():
    ts = _targets(3)
    fig = make_publication_prospectivity(
        _prob(), grid=_geo_grid(), deposit_points=np.array([[0.5, 0.5]]),
        targets=ts)
    # 左：地图轴 + colorbar 轴；右：直方图轴 -> 至少 3 个轴
    assert len(fig.axes) >= 3
    save_figure_png(fig, os.path.join(tempfile.gettempdir(), '_t_pub.png'))
    plt.close(fig)


def test_publication_prospectivity_no_targets():
    # 无靶区时也应返回含直方图的两子图图，不抛错
    fig = make_publication_prospectivity(_prob(), grid=_proj_grid())
    assert len(fig.axes) >= 2
    plt.close(fig)


def test_prospectivity_map_with_targets():
    ts = _targets(2)
    fig = make_prospectivity_map(_prob(), grid=_geo_grid(), targets=ts)
    assert len(fig.axes) >= 2
    plt.close(fig)
