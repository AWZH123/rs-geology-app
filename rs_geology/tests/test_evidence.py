# -*- coding: utf-8 -*-
"""证据层管线测试：矢量/点 → 栅格统一网格（统一 CRS / 重叠优先级 / 落盘）。"""
import json
import numpy as np
import pytest

from rs_geology.core.sample_data import generate_sample_data_package
from rs_geology.core.evidence import (
    UnifiedGrid, read_vector, rasterize_vector, build_evidence_stack, save_layer_as_geotiff,
    distance_transform, proximity_layer, buffer_zones, density_layer, contact_zone,
)


@pytest.fixture
def sample_vectors(tmp_path):
    pkg = generate_sample_data_package(str(tmp_path), n_geochem=20)
    # 构造一个岩性多边形矢量（Polygon）作为第三类证据
    litho = {"type": "FeatureCollection", "features": [
        {"type": "Feature",
         "geometry": {"type": "Polygon",
                      "coordinates": [[[100.1, 29.7], [100.4, 29.7], [100.4, 29.95], [100.1, 29.95], [100.1, 29.7]]]},
         "properties": {"code": 1}},
        {"type": "Feature",
         "geometry": {"type": "Polygon",
                      "coordinates": [[[100.4, 29.7], [100.7, 29.7], [100.7, 29.95], [100.4, 29.95], [100.4, 29.7]]]},
         "properties": {"code": 2}},
    ]}
    (tmp_path / "litho.geojson").write_text(json.dumps(litho))
    return pkg['faults'], pkg['deposits'], str(tmp_path / "litho.geojson")


def test_read_vector_geojson(sample_vectors):
    faults, deposits, _ = sample_vectors
    gf = read_vector(faults)
    gd = read_vector(deposits)
    assert len(gf.geometries) == 3
    assert len(gd.geometries) == 4
    assert gf.geometries[0]['type'] == 'LineString'
    assert gd.geometries[0]['type'] == 'Point'


def test_unified_grid_from_vectors(sample_vectors):
    faults, deposits, litho = sample_vectors
    gf, gd, gl = read_vector(faults), read_vector(deposits), read_vector(litho)
    grid = UnifiedGrid.from_vectors([gf, gd, gl], resolution=0.01, crs='EPSG:4326')
    assert grid.width > 0 and grid.height > 0
    assert grid.shape == (grid.height, grid.width)
    assert grid.crs == 'EPSG:4326'


def test_rasterize_points_presence(sample_vectors):
    faults, deposits, _ = sample_vectors
    gd = read_vector(deposits)
    grid = UnifiedGrid.from_vectors([gd], resolution=0.01, crs='EPSG:4326')
    arr = rasterize_vector(gd, grid, burn_value=1.0, dtype=np.uint8)
    # 4 个矿点应各自落到 1 个像元
    assert int((arr > 0).sum()) == len(gd.geometries)


def test_rasterize_polygon_value_field(sample_vectors):
    faults, deposits, litho = sample_vectors
    gl = read_vector(litho)
    grid = UnifiedGrid.from_vectors([gl], resolution=0.01, crs='EPSG:4326')
    arr = rasterize_vector(gl, grid, value_field='code', dtype=np.int32, all_touched=True)
    assert set(np.unique(arr).tolist()) == {0, 1, 2}


def test_rasterize_overlap_priority():
    # poly1(code1) 小、poly2(code9) 大；行序 [p1, p2]。
    # 无优先级：p2 后画 → 重叠区=9；有优先级(p1.pri=2>p2.pri=1)：p1 后画 → 重叠区=1
    poly = {"type": "FeatureCollection", "features": [
        {"type": "Feature",
         "geometry": {"type": "Polygon",
                      "coordinates": [[[100.2, 29.8], [100.5, 29.8], [100.5, 30.0], [100.2, 30.0], [100.2, 29.8]]]},
         "properties": {"code": 1, "pri": 2}},
        {"type": "Feature",
         "geometry": {"type": "Polygon",
                      "coordinates": [[[100.3, 29.85], [100.6, 29.85], [100.6, 30.05], [100.3, 30.05], [100.3, 29.85]]]},
         "properties": {"code": 9, "pri": 1}},
    ]}
    import tempfile, os
    p = os.path.join(tempfile.mkdtemp(), "p.geojson")
    open(p, 'w').write(json.dumps(poly))
    gp = read_vector(p)
    g = UnifiedGrid.from_vectors([gp], resolution=0.01, crs='EPSG:4326')
    only1 = rasterize_vector(gp.__class__(geometries=[gp.geometries[0]], properties=[gp.properties[0]], crs='EPSG:4326'),
                             g, value_field='code', all_touched=True, dtype=np.int32)
    only2 = rasterize_vector(gp.__class__(geometries=[gp.geometries[1]], properties=[gp.properties[1]], crs='EPSG:4326'),
                             g, value_field='code', all_touched=True, dtype=np.int32)
    overlap = (only1 > 0) & (only2 > 0)
    no_pri = rasterize_vector(gp, g, value_field='code', all_touched=True, dtype=np.int32)
    with_pri = rasterize_vector(gp, g, value_field='code', priority_field='pri', all_touched=True, dtype=np.int32)
    assert np.unique(no_pri[overlap]).tolist() == [9]
    assert np.unique(with_pri[overlap]).tolist() == [1]


def test_build_evidence_stack(sample_vectors):
    faults, deposits, litho = sample_vectors
    gf, gd, gl = read_vector(faults), read_vector(deposits), read_vector(litho)
    grid = UnifiedGrid.from_vectors([gf, gd, gl], resolution=0.01, crs='EPSG:4326')
    stack = build_evidence_stack([
        {'name': 'faults', 'path': faults, 'burn_value': 1.0, 'dtype': np.uint8},
        {'name': 'deposits', 'path': deposits, 'burn_value': 1.0, 'dtype': np.uint8},
        {'name': 'lithology', 'path': litho, 'value_field': 'code', 'dtype': np.int32, 'all_touched': True},
    ], grid)
    assert set(stack.keys()) == {'faults', 'deposits', 'lithology'}
    assert stack['faults'].shape == grid.shape


def test_save_layer_as_geotiff(sample_vectors, tmp_path):
    faults, deposits, litho = sample_vectors
    gf = read_vector(faults)
    grid = UnifiedGrid.from_vectors([gf], resolution=0.01, crs='EPSG:4326')
    arr = rasterize_vector(gf, grid, burn_value=1.0, dtype=np.uint8)
    out = str(tmp_path / "faults_evi.tif")
    save_layer_as_geotiff(arr, grid, out, dtype=np.uint8)
    try:
        import rasterio
        with rasterio.open(out) as ds:
            assert ds.count == 1
            assert ds.crs.to_string() == 'EPSG:4326'
            assert ds.shape == grid.shape
    except ImportError:
        pytest.skip("rasterio 不可用")


# ---------------- 空间邻近性证据 ----------------

def test_distance_transform_units():
    """距离场应以 CRS 单位（而非像元数）计量。"""
    grid = UnifiedGrid.from_bounds((0, 0, 100, 100), resolution=10.0, crs='EPSG:32649')
    mask = np.zeros(grid.shape, dtype=np.uint8)
    mask[0, 0] = 1
    dist = distance_transform(mask, grid)
    assert dist[0, 0] == 0
    assert np.isclose(dist[0, 3], 30.0)      # 3 像元 × 10 m
    assert np.isclose(dist[4, 0], 40.0)
    # 截断
    dist2 = distance_transform(mask, grid, max_distance=25.0)
    assert dist2.max() <= 25.0 + 1e-6


def test_distance_transform_empty_mask():
    grid = UnifiedGrid.from_bounds((0, 0, 100, 100), resolution=10.0)
    mask = np.zeros(grid.shape, dtype=np.uint8)
    d = distance_transform(mask, grid, max_distance=999.0)
    assert np.all(d == 999.0)


def test_proximity_layer_faults(sample_vectors):
    """距断裂距离：断裂上为 0，远离处递增。"""
    faults, _, _ = sample_vectors
    gf = read_vector(faults)
    grid = UnifiedGrid.from_vectors([gf], resolution=0.01, crs='EPSG:4326')
    dist = proximity_layer(gf, grid, all_touched=True)
    assert dist.shape == grid.shape
    assert dist.min() == 0.0
    assert dist.max() > 0.0
    # 截断生效
    dist_cut = proximity_layer(gf, grid, max_distance=0.05, all_touched=True)
    assert dist_cut.max() <= 0.05 + 1e-6


def test_buffer_zones_classes():
    dist = np.array([[0.0, 500.0], [600.0, 2500.0]])
    zones = buffer_zones(dist, [500, 1000, 2000])
    assert zones.tolist() == [[0, 0], [1, 3]]
    with pytest.raises(ValueError):
        buffer_zones(dist, [])


def test_density_layer_deposits(sample_vectors):
    """矿点密度：矿点附近密度最高，且非负。"""
    _, deposits, _ = sample_vectors
    gd = read_vector(deposits)
    grid = UnifiedGrid.from_vectors([gd], resolution=0.01, crs='EPSG:4326')
    dens = density_layer(gd, grid, radius=0.05)
    assert dens.shape == grid.shape
    assert dens.min() >= 0.0
    assert dens.max() > 0.0
    # 更大的半径 → 峰值被摊薄
    dens_big = density_layer(gd, grid, radius=0.15)
    assert dens_big.max() <= dens.max() + 1e-6


def test_contact_zone_from_lithology(sample_vectors):
    """接触带：两个相邻岩性单元之间应识别出界线。"""
    _, _, litho = sample_vectors
    gl = read_vector(litho)
    grid = UnifiedGrid.from_vectors([gl], resolution=0.01, crs='EPSG:4326')
    arr = rasterize_vector(gl, grid, value_field='code', dtype=np.int32, all_touched=True)
    # 只取岩体 code=1 与围岩的接触面
    cz = contact_zone(arr, grid, target_codes=[1])
    assert cz.dtype == np.uint8
    assert int(cz.sum()) > 0
    # 加宽后接触带像元变多
    cz_wide = contact_zone(arr, grid, target_codes=[1], width=0.03)
    assert int(cz_wide.sum()) >= int(cz.sum())
    # 不指定 target_codes 时取全部岩性界线，范围应更大
    cz_all = contact_zone(arr, grid)
    assert int(cz_all.sum()) >= int(cz.sum())
