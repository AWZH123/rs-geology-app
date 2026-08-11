# -*- coding: utf-8 -*-
"""DEM 衍生要素测试：坡面形态（与解析解对比）+ 水文分析（守恒性与拓扑）。"""
import numpy as np
import pytest

from rs_geology.core.terrain import (
    slope, aspect, hillshade, curvature, roughness,
    fill_sinks, flow_direction, flow_accumulation, stream_network,
    distance_to_stream, twi, dem_derivatives, degrees_to_meters,
)


@pytest.fixture
def tilted_plane():
    """z = 0.5x 的恒定坡面，解析坡度 = arctan(0.5) = 26.565°，坡向正西 270°。"""
    n, cs = 20, 10.0
    return np.tile(0.5 * np.arange(n) * cs, (n, 1)), cs


@pytest.fixture
def cone():
    """圆锥山峰，坡度处处为 arctan(0.5)。"""
    yy, xx = np.mgrid[0:41, 0:41]
    r = np.sqrt((xx - 20) ** 2 + (yy - 20) ** 2)
    return (20 - r) * 5.0, 10.0


@pytest.fixture
def v_valley():
    """V 形谷 + 纵向坡降，汇流应集中到谷底。"""
    vx = np.abs(np.arange(41) - 20)
    dem = np.tile(vx * 4.0, (41, 1)) + np.arange(41, 0, -1).reshape(-1, 1) * 2.0
    return dem, 10.0


# ---------------- 坡面形态 ----------------

def test_slope_matches_analytic(tilted_plane):
    dem, cs = tilted_plane
    s = slope(dem, cs)
    expected = np.degrees(np.arctan(0.5))
    # 内部区域应精确等于解析解（边界受反射填充影响，排除）
    assert np.allclose(s[2:-2, 2:-2], expected, atol=1e-4)


def test_slope_units(tilted_plane):
    dem, cs = tilted_plane
    inner = (slice(2, -2), slice(2, -2))
    assert np.allclose(slope(dem, cs, units='percent')[inner], 50.0, atol=1e-3)
    assert np.allclose(slope(dem, cs, units='radian')[inner], np.arctan(0.5), atol=1e-5)
    # z_factor 放大高程 → 坡度变陡
    assert slope(dem, cs, z_factor=2.0)[10, 10] > slope(dem, cs)[10, 10]


def test_aspect_west_facing(tilted_plane):
    """高程随 x 增大而升高 → 坡面朝西下降 → 坡向 270°。"""
    dem, cs = tilted_plane
    a = aspect(dem, cs)
    assert np.allclose(a[2:-2, 2:-2], 270.0, atol=1e-3)


def test_aspect_flat_returns_sentinel():
    flat = np.ones((10, 10)) * 100.0
    a = aspect(flat, 10.0, flat_value=-1.0)
    assert np.all(a == -1.0)


def test_hillshade_range_and_illumination(cone):
    dem, cs = cone
    hs = hillshade(dem, cs, azimuth=315.0, altitude=45.0)
    assert np.nanmin(hs) >= 0 and np.nanmax(hs) <= 255
    # 西北光照：山峰西北坡应显著亮于东南坡（背光）
    assert hs[10, 10] > hs[30, 30] + 50
    # 换成东南光照，明暗应当反转
    hs_se = hillshade(dem, cs, azimuth=135.0, altitude=45.0)
    assert hs_se[30, 30] > hs_se[10, 10] + 50


def test_hillshade_flat_equals_sin_altitude():
    """水平面的晕渲值应等于 sin(高度角)×255，与方位角无关。"""
    flat = np.ones((10, 10)) * 100.0
    for az in (0.0, 90.0, 315.0):
        hs = hillshade(flat, 10.0, azimuth=az, altitude=30.0)
        assert np.allclose(hs, np.sin(np.deg2rad(30.0)) * 255.0, atol=1e-3)


def test_aspect_cardinal_directions():
    """四个基本朝向的坡向应分别为 0/90/180/270。"""
    n, cs = 12, 10.0
    x = np.arange(n) * cs
    y = np.arange(n).reshape(-1, 1) * cs
    inner = (slice(2, -2), slice(2, -2))
    # 向北降低（行号小=北，故高程随行号增大而升高）→ 坡向 0（北）
    assert np.allclose(aspect(np.tile(y, (1, n)), cs)[inner], 0.0, atol=1e-3)
    # 向东降低 → 坡向 90
    assert np.allclose(aspect(np.tile(-x, (n, 1)), cs)[inner], 90.0, atol=1e-3)
    # 向南降低 → 坡向 180
    assert np.allclose(aspect(np.tile(-y, (1, n)), cs)[inner], 180.0, atol=1e-3)
    # 向西降低 → 坡向 270
    assert np.allclose(aspect(np.tile(x, (n, 1)), cs)[inner], 270.0, atol=1e-3)


def test_curvature_signs():
    """凸起（山包）与凹陷（洼地）的总曲率应反号。"""
    yy, xx = np.mgrid[0:21, 0:21]
    r2 = (xx - 10) ** 2 + (yy - 10) ** 2
    bump = 100.0 - 0.5 * r2
    dip = 100.0 + 0.5 * r2
    cb = curvature(bump, 10.0)
    cd = curvature(dip, 10.0)
    assert cb['total'][10, 10] * cd['total'][10, 10] < 0
    assert set(cb.keys()) == {'profile', 'plan', 'total'}


def test_roughness_flat_vs_rugged():
    flat = np.ones((20, 20)) * 50.0
    rng = np.random.default_rng(0)
    rugged = flat + rng.normal(0, 20, (20, 20))
    assert np.nanmean(roughness(flat)) == pytest.approx(0.0, abs=1e-6)
    assert np.nanmean(roughness(rugged)) > 10.0


# ---------------- 水文 ----------------

def test_fill_sinks_removes_pit():
    dem = np.ones((7, 7)) * 10.0
    dem[3, 3] = 2.0
    filled = fill_sinks(dem)
    assert filled[3, 3] > 9.9
    # 填平只抬升不下降
    assert np.all(filled >= dem - 1e-6)


def test_fill_sinks_preserves_slope(v_valley):
    dem, cs = v_valley
    filled = fill_sinks(dem)
    # 本来就无洼地的地形应基本不变
    assert np.allclose(filled, dem, atol=1e-3)


def test_flow_direction_codes(v_valley):
    dem, cs = v_valley
    fdir = flow_direction(dem, cs)
    valid_codes = {0, 1, 2, 4, 8, 16, 32, 64, 128}
    assert set(np.unique(fdir).tolist()).issubset(valid_codes)


def test_flow_accumulation_ramp_conservation():
    """单向斜面：每列自上而下累积 1..n，底行应等于行数。"""
    n = 30
    ramp = np.tile(np.arange(n, 0, -1).reshape(-1, 1) * 3.0, (1, n))
    acc = flow_accumulation(ramp, 10.0)
    assert np.allclose(acc[0], 1.0)
    assert np.allclose(acc[-1], float(n))
    # 总量 = 各列 1+2+...+n 之和
    assert np.nansum(acc) == pytest.approx(n * n * (n + 1) / 2.0)


def test_flow_accumulation_valley_focus(v_valley):
    dem, cs = v_valley
    acc = flow_accumulation(dem, cs)
    # 谷底列累积量应远大于侧翼
    assert acc[:, 20].max() > 10 * acc[:, 5].max()
    # 出口累积量 = 全部像元数
    assert np.nanmax(acc) == pytest.approx(dem.size)


def test_stream_network_threshold(v_valley):
    dem, cs = v_valley
    acc = flow_accumulation(dem, cs)
    dense = stream_network(acc, threshold=20)
    sparse = stream_network(acc, threshold=500)
    assert dense.sum() > sparse.sum()
    assert set(np.unique(dense).tolist()).issubset({0, 1})


def test_distance_to_stream(v_valley):
    dem, cs = v_valley
    acc = flow_accumulation(dem, cs)
    net = stream_network(acc, percentile=97)
    d = distance_to_stream(net, cs)
    assert d.min() == 0.0                       # 水系上为 0
    assert d.max() > 0.0
    d_cut = distance_to_stream(net, cs, max_distance=50.0)
    assert d_cut.max() <= 50.0 + 1e-6


def test_distance_to_stream_empty():
    net = np.zeros((10, 10), dtype=np.uint8)
    d = distance_to_stream(net, 10.0, max_distance=99.0)
    assert np.all(d == 99.0)


def test_twi_valley_higher_than_flank(v_valley):
    dem, cs = v_valley
    acc = flow_accumulation(dem, cs)
    t = twi(acc, slope(dem, cs), cs)
    assert np.nanmean(t[:, 19:22]) > np.nanmean(t[:, 3:8])


# ---------------- NaN 与管线 ----------------

def test_nan_propagation(cone):
    dem, cs = cone
    dem = dem.copy()
    dem[0:3, 0:3] = np.nan
    assert np.isnan(slope(dem, cs)[1, 1])
    assert np.isnan(aspect(dem, cs)[1, 1])
    assert np.isnan(fill_sinks(dem)[1, 1])
    assert np.isnan(flow_accumulation(dem, cs)[1, 1])


def test_dem_derivatives_full(cone):
    dem, cs = cone
    res = dem_derivatives(dem, cs)
    expected = {'slope', 'aspect', 'hillshade', 'profile_curv', 'plan_curv',
                'roughness', 'flow_acc', 'stream', 'dist_stream', 'twi'}
    assert set(res.keys()) == expected
    assert all(v.shape == dem.shape for v in res.values())


def test_dem_derivatives_subset(cone):
    dem, cs = cone
    res = dem_derivatives(dem, cs, include=['slope', 'dist_stream'])
    assert set(res.keys()) == {'slope', 'dist_stream'}


def test_degrees_to_meters():
    # 赤道附近 0.01° ≈ 1113 m；高纬收缩
    assert degrees_to_meters(0.01, 0.0) == pytest.approx(1113.2, rel=0.01)
    assert degrees_to_meters(0.01, 60.0) < degrees_to_meters(0.01, 0.0)
