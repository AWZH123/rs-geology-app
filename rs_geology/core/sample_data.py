# -*- coding: utf-8 -*-
"""
示例数据包生成

一键生成可用于教学演示和软件测试的示例数据：
- sample_landsat.tif：模拟 Landsat 8 OLI 6 波段多光谱影像
- sample_truth.tif：地物真值标签（蚀变、植被、水体、背景）
- sample_geochem.csv：模拟岩石地球化学分析数据
- sample_faults.geojson：模拟线性构造（断裂）
- sample_deposits.geojson：模拟矿点/采样点
- README.txt：数据说明
"""

from pathlib import Path
from typing import Union

import numpy as np
import pandas as pd

from .rs_algorithms.simulation import generate_simulated_rs_data


def generate_sample_data_package(output_dir: Union[str, Path], size: int = 256, n_geochem: int = 60):
    """在 output_dir 中生成完整示例数据包。"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(42)
    bands, truth, _ = generate_simulated_rs_data(size)

    # ---- 1. 多光谱影像 ----
    import rasterio
    from rasterio.transform import from_origin

    # 模拟 30m 分辨率，左上角经纬度 (100, 30)
    transform = from_origin(100.0, 30.0, 30.0, 30.0)
    profile = {
        'driver': 'GTiff',
        'height': size,
        'width': size,
        'count': len(bands),
        'dtype': np.float32,
        'crs': 'EPSG:4326',
        'transform': transform,
        'compress': 'lzw',
    }
    raster_path = output_dir / 'sample_landsat.tif'
    with rasterio.open(raster_path, 'w', **profile) as dst:
        for i, (name, arr) in enumerate(bands.items(), start=1):
            dst.write(arr, i)
            dst.set_band_description(i, name)

    # ---- 2. 地物真值标签 ----
    truth_profile = profile.copy()
    truth_profile['count'] = 1
    truth_profile['dtype'] = np.uint8
    truth_profile.pop('compress', None)
    truth_path = output_dir / 'sample_truth.tif'
    with rasterio.open(truth_path, 'w', **truth_profile) as dst:
        dst.write(truth, 1)
        dst.set_band_description(1, 'label')

    # ---- 3. 地球化学数据 ----
    df = _generate_geochem_table(rng, n=n_geochem)
    csv_path = output_dir / 'sample_geochem.csv'
    df.to_csv(csv_path, index=False, encoding='utf-8-sig')

    # ---- 4. 矢量数据（使用纯 Python 生成 GeoJSON，避免强制依赖 geopandas） ----
    lines = [
        [(100.2, 29.8), (100.5, 29.9), (100.8, 29.85)],
        [(100.1, 29.7), (100.4, 29.6), (100.7, 29.65)],
        [(100.6, 30.0), (100.65, 29.9), (100.7, 29.8)],
    ]
    faults_path = output_dir / 'sample_faults.geojson'
    _write_geojson_lines(lines, faults_path, properties=[{'type': 'fault'}] * len(lines))

    points = [
        (100.45, 29.92),
        (100.48, 29.88),
        (100.72, 29.82),
        (100.25, 29.68),
    ]
    deposits_path = output_dir / 'sample_deposits.geojson'
    _write_geojson_points(points, deposits_path, names=[f'deposit_{i+1}' for i in range(len(points))])

    # ---- 5. README ----
    readme_path = output_dir / 'README.txt'
    readme_path.write_text(_readme_text(), encoding='utf-8')

    return {
        'raster': raster_path,
        'truth': truth_path,
        'geochem': csv_path,
        'faults': faults_path,
        'deposits': deposits_path,
        'readme': readme_path,
    }


def _generate_geochem_table(rng, n: int = 60) -> pd.DataFrame:
    """生成包含主量、微量、REE 的示例地球化学表。"""
    records = []
    for i in range(n):
        # 两类岩石：基性 / 中酸性
        is_mafic = rng.random() < 0.4
        sio2 = rng.normal(48 if is_mafic else 68, 4)
        al2o3 = rng.normal(15, 2)
        fe2o3 = rng.normal(10 if is_mafic else 4, 1.5)
        mgo = rng.normal(8 if is_mafic else 2, 1.5)
        cao = rng.normal(9 if is_mafic else 3, 1.5)
        na2o = rng.normal(2.5, 0.5)
        k2o = rng.normal(1.5 if is_mafic else 3.5, 0.8)
        tio2 = rng.normal(1.5 if is_mafic else 0.6, 0.2)
        mno = rng.normal(0.15, 0.05)
        p2o5 = rng.normal(0.2, 0.08)

        la = rng.lognormal(2.5 if is_mafic else 3.0, 0.4)
        ce = la * rng.uniform(1.8, 2.3)
        nd = la * rng.uniform(0.8, 1.2)
        y = rng.lognormal(1.5, 0.4)
        nb = rng.lognormal(1.0 if is_mafic else 1.8, 0.4)
        rb = rng.lognormal(2.0 if is_mafic else 3.0, 0.4)
        yb = y * rng.uniform(0.08, 0.15)
        ta = nb * rng.uniform(0.05, 0.08)
        au = rng.exponential(0.5)  # ppm

        records.append({
            'sample_id': f'S{i+1:03d}',
            'SiO2': max(sio2, 30),
            'Al2O3': max(al2o3, 5),
            'Fe2O3': max(fe2o3, 0.5),
            'MgO': max(mgo, 0.1),
            'CaO': max(cao, 0.1),
            'Na2O': max(na2o, 0.1),
            'K2O': max(k2o, 0.1),
            'TiO2': max(tio2, 0.05),
            'MnO': max(mno, 0.01),
            'P2O5': max(p2o5, 0.01),
            'La': la,
            'Ce': ce,
            'Nd': nd,
            'Y': y,
            'Nb': nb,
            'Rb': rb,
            'Yb': yb,
            'Ta': ta,
            'Au_ppm': au,
        })
    return pd.DataFrame(records)


def _write_geojson_lines(lines, path, properties=None):
    """将线段列表写入 GeoJSON 文件。"""
    import json
    if properties is None:
        properties = [{} for _ in lines]
    features = []
    for coords, props in zip(lines, properties):
        features.append({
            "type": "Feature",
            "geometry": {"type": "LineString", "coordinates": coords},
            "properties": props,
        })
    collection = {"type": "FeatureCollection", "features": features}
    Path(path).write_text(json.dumps(collection, ensure_ascii=False, indent=2), encoding='utf-8')


def _write_geojson_points(points, path, names=None):
    """将点列表写入 GeoJSON 文件。"""
    import json
    if names is None:
        names = [f'point_{i+1}' for i in range(len(points))]
    features = []
    for (x, y), name in zip(points, names):
        features.append({
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [x, y]},
            "properties": {"name": name},
        })
    collection = {"type": "FeatureCollection", "features": features}
    Path(path).write_text(json.dumps(collection, ensure_ascii=False, indent=2), encoding='utf-8')


def _readme_text() -> str:
    return """遥感地质学软件示例数据包
================================

本目录由软件内置的"生成示例数据包"功能自动生成，用于教学演示与功能测试。

文件说明
--------
sample_landsat.tif   模拟 Landsat 8 OLI 多光谱影像（B2-B7，6 个波段）
sample_truth.tif     地物真值标签：0 背景、1 蚀变、2 植被、3 水体
sample_geochem.csv   模拟岩石地球化学分析数据（含主量、微量、REE、Au 品位）
sample_faults.geojson    模拟线性构造/断裂
sample_deposits.geojson  模拟矿点/采样点

使用建议
--------
1. 使用"文件 -> 加载文件夹"加载 sample_landsat.tif 所在目录，进行 RGB 合成、指数计算。
2. 使用"地球化学"页加载 sample_geochem.csv，绘制 Harker 图、REE 配分图。
3. 使用"成矿预测"页将 sample_faults.geojson / sample_deposits.geojson 转为栅格特征。
4. 使用"工具 -> 卷帘对比"对比不同指数或处理前后的影像。

坐标系统
--------
所有栅格与矢量数据均使用 EPSG:4326（WGS84），空间分辨率 30m。
"""
