# -*- coding: utf-8 -*-
"""
成矿预测证据集成 + 已知矿点辅助工具（阶段 1 知识驱动预测）。

- 已知矿点读取与栅格化（对齐统一证据网格）
- 证据层二值化（供 WofE 使用）
- 对既有 wofe / ahp / fuzzy 流程的薄封装，统一输入为 {层名: 2D ndarray}
"""
from typing import Dict, List, Optional, Tuple, Union

import json
import numpy as np
import logging

from ..evidence import UnifiedGrid, read_vector

logger = logging.getLogger('rs_geology')


# ----------------------------------------------------------------- 矿点读取
def read_deposit_points(path: str) -> np.ndarray:
    """
    读取已知矿点坐标，返回 (N, 2) 的世界坐标数组 (x, y)。

    支持：
      - GeoJSON：所有 geometry.type == 'Point' 的 [x, y]
      - CSV：含 'x'/'y' 或 'lon'/'lat' 或 'X'/'Y' 列
    """
    path = str(path)
    if path.lower().endswith('.geojson') or path.lower().endswith('.json'):
        with open(path, 'r', encoding='utf-8') as f:
            gj = json.load(f)
        coords = []
        feats = gj.get('features', [])
        if not feats and isinstance(gj, list):
            feats = gj
        for feat in feats:
            geom = feat.get('geometry', {}) or {}
            if geom.get('type') == 'Point':
                c = geom.get('coordinates')
                if c and len(c) >= 2:
                    coords.append((float(c[0]), float(c[1])))
            # 兼容属性里直接带坐标
        if not coords:
            # 尝试从属性读取
            for feat in feats:
                props = feat.get('properties', {}) or {}
                x = props.get('x') or props.get('X') or props.get('lon') or props.get('longitude')
                y = props.get('y') or props.get('Y') or props.get('lat') or props.get('latitude')
                if x is not None and y is not None:
                    coords.append((float(x), float(y)))
        if not coords:
            raise ValueError(f"GeoJSON 中未找到 Point 坐标: {path}")
        return np.array(coords, dtype=np.float64)

    # CSV
    try:
        import pandas as pd
    except ImportError:
        raise ImportError("读取 CSV 需要 pandas")
    df = pd.read_csv(path)
    for cols in (['x', 'y'], ['X', 'Y'], ['lon', 'lat'], ['longitude', 'latitude']):
        if cols[0] in df.columns and cols[1] in df.columns:
            return df[[cols[0], cols[1]]].to_numpy(dtype=np.float64)
    raise ValueError(f"CSV 中未找到坐标列 (期望 x,y / X,Y / lon,lat): {path}")


def rasterize_points_to_mask(coords: np.ndarray, grid: UnifiedGrid,
                             radius: float = 0.0) -> np.ndarray:
    """
    把矿点坐标栅格化为二值掩膜，对齐 grid 的 bounds/resolution。

    radius: 矿点影响半径（与 resolution 同单位），>0 时点膨胀为小圆斑。
    """
    transform = grid.transform()
    height, width = grid.shape
    mask = np.zeros((height, width), dtype=np.uint8)
    a = transform.a  # x 像元宽（正）
    e = transform.e  # y 像元高（负）
    c = transform.c  # 左上角 x
    f = transform.f  # 左上角 y

    if radius <= 0:
        for x, y in coords:
            col = int(round((x - c) / a))
            row = int(round((f - y) / (-e)))
            if 0 <= row < height and 0 <= col < width:
                mask[row, col] = 1
    else:
        r_px = max(1, int(round(radius / abs(a))))
        rr, cc = np.ogrid[-r_px:r_px + 1, -r_px:r_px + 1]
        circle = rr ** 2 + cc ** 2 <= r_px ** 2
        for x, y in coords:
            col = int(round((x - c) / a))
            row = int(round((f - y) / (-e)))
            if 0 <= row < height and 0 <= col < width:
                r0, r1 = max(0, row - r_px), min(height, row + r_px + 1)
                c0, c1 = max(0, col - r_px), min(width, col + r_px + 1)
                mask[r0:r1, c0:c1][circle[r0 - (row - r_px):r1 - (row - r_px),
                                        c0 - (col - r_px):c1 - (col - r_px)]] = 1
    n = int(mask.sum())
    logger.info(f"矿点栅格化：{len(coords)} 个点 -> {n} 个像元掩膜（半径={radius}）")
    return mask


# ----------------------------------------------------------------- 二值化
def binarize_layer(layer: np.ndarray, mode: str = 'nonzero',
                   threshold: float = 0.0) -> np.ndarray:
    """
    把证据层二值化为 WofE 需要的 {1=证据存在, 0=不存在, nan=无效}。

    mode:
      'nonzero'    : 非零有限值 = 1（默认，适用于接触带/分区≥1）
      'ge'         : layer >= threshold = 1
      'le'         : layer <= threshold = 1
      'equal'      : layer == threshold = 1（用于岩性代码/分区编号）
    """
    arr = np.asarray(layer, dtype=np.float32)
    valid = np.isfinite(arr)
    out = np.full(arr.shape, np.nan, dtype=np.float32)
    if mode == 'nonzero':
        present = valid & (arr != 0)
    elif mode == 'ge':
        present = valid & (arr >= threshold)
    elif mode == 'le':
        present = valid & (arr <= threshold)
    elif mode == 'equal':
        present = valid & (arr == threshold)
    else:
        raise ValueError(f"未知二值化模式: {mode}")
    out[present] = 1.0
    out[valid & ~present] = 0.0
    return out


def build_wofe_evidence(layers: Dict[str, np.ndarray],
                        specs: Dict[str, Dict]) -> Dict[str, np.ndarray]:
    """
    layers: {name: 2D ndarray}
    specs:  {name: {'mode': str, 'threshold': float}}
    返回二值化的证据层 dict（仅含 specs 中指定的层）。
    """
    out = {}
    for name, spec in specs.items():
        if name not in layers:
            logger.warning(f"WofE 证据层 {name} 不存在，跳过")
            continue
        out[name] = binarize_layer(layers[name], spec.get('mode', 'nonzero'),
                                  float(spec.get('threshold', 0.0)))
    if not out:
        raise ValueError("没有任何可二值化的证据层")
    return out


# ----------------------------------------------------------------- 薄封装
def run_wofe(layers: Dict[str, np.ndarray], deposit_mask: np.ndarray,
             specs: Dict[str, Dict], prior_prob: float = 0.5,
             min_contrast: Optional[float] = None) -> Dict:
    """WofE 集成：二值化 -> wofe_pipeline -> 后验概率图。"""
    binary = build_wofe_evidence(layers, specs)
    result = _wofe_pipeline(binary, deposit_mask, prior_prob, min_contrast)
    result['binary_evidence'] = binary
    result['method'] = 'WofE'
    return result


def run_ahp(layers: Dict[str, np.ndarray], criteria: List[str],
            comparisons: Optional[Dict[str, float]] = None,
            normalize: bool = True) -> Dict:
    """AHP 集成：加权综合（无需矿点）。"""
    from .ahp import ahp_pipeline
    ev = {c: layers[c] for c in criteria if c in layers}
    result = ahp_pipeline(list(ev.keys()), comparisons, ev, normalize_layers=normalize)
    fav = result.get('favorability')
    result['favorability'] = fav
    result['prediction'] = fav
    result['method'] = 'AHP'
    return result


def run_fuzzy(layers: Dict[str, np.ndarray], fuzzy_configs: List[Dict],
              operator: str = 'gamma', weights: Optional[np.ndarray] = None,
              gamma: float = 0.5) -> Dict:
    """模糊逻辑集成。fuzzy_configs 每项含 name/func_type/params。"""
    from .fuzzy_logic import fuzzy_pipeline
    result = fuzzy_pipeline(layers, fuzzy_configs, operator=operator,
                            weights=weights, gamma=gamma)
    agg = result.get('aggregated')
    result['favorability'] = agg
    result['prediction'] = agg
    result['method'] = 'Fuzzy'
    return result


def _wofe_pipeline(binary, deposit_mask, prior_prob, min_contrast):
    """延迟导入避免循环；直接调用核心 wofe_pipeline。"""
    from .weights_of_evidence import wofe_pipeline as _wp
    return _wp(binary, deposit_mask, prior_prob=prior_prob, min_contrast=min_contrast)


def build_fuzzy_configs(layers: Dict[str, np.ndarray], names: List[str],
                        func_types: List[str], inverts: List[bool]) -> List[Dict]:
    """
    由选定证据层自动构造模糊化配置（membership 参数从数据分布估计）。

    - linear：min-max 归一化到 [0,1]；invert 时取 1-x
    - gaussian：center=中位数, sigma=标准差（截断下限）
    - sigmoid：center=中位数, gain=1（或 1/std 增强）
    返回 fuzzy_pipeline 所需的 fuzzy_configs 列表。
    """
    configs = []
    for name, ft, inv in zip(names, func_types, inverts):
        if name not in layers:
            continue
        arr = np.asarray(layers[name], dtype=np.float32)
        valid = arr[np.isfinite(arr)]
        if valid.size == 0:
            continue
        vmin, vmax = float(valid.min()), float(valid.max())
        if vmax <= vmin:
            vmax = vmin + 1e-6
        median = float(np.median(valid))
        std = float(np.std(valid)) or 1e-6
        if ft == 'gaussian':
            params = {'center': median, 'sigma': max(std, 1e-6)}
        elif ft == 'sigmoid':
            params = {'center': median, 'gain': 1.0 / max(std, 1e-6)}
        else:  # linear
            params = {'a': vmin, 'b': vmax, 'increasing': not inv}
        # 对 linear 的 invert 已在 increasing 体现；gaussian/sigmoid 通过后续取反处理
        cfg = {'name': name, 'func_type': ft, 'params': params}
        if ft in ('gaussian', 'sigmoid') and inv:
            # 用 z/s 形状实现"高值=不利"：gaussian 取反用 sigmoid(z) 近似代价，简单起见对结果取反在聚合后处理
            # 这里改用 linear 取反以保证语义清晰
            cfg = {'name': name, 'func_type': 'linear',
                   'params': {'a': vmin, 'b': vmax, 'increasing': True}}
        configs.append(cfg)
    return configs
