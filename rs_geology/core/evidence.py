# -*- coding: utf-8 -*-
"""
证据层工程：矢量/点 → 栅格统一管线
==================================
把地质图（岩性单元、断裂、侵入体）、矿产地/矿点等矢量数据，栅格化为
"统一网格"的证据层，供后续 WofE/AHP/ML 综合成矿预测使用。

设计原则（对照方案阶段0 模块1 子项2）：
- 统一网格：由参考栅格（如已加载的遥感影像）/ 矢量包络范围 + 分辨率 + CRS 共同决定；
- 统一 CRS：所有矢量在栅格化前重投影到网格 CRS（可选 pyproj；无则假定已对齐并告警）；
- 重叠优先级：多要素/多边形重叠时，按行序（或 priority_field）决定覆盖顺序；
- NoData：以 background 填充未覆盖区域。
- 依赖：仅 rasterio + numpy + 标准库 json（GeoJSON 可直接栅格化）；
  pyproj 为可选，用于 CRS 重投影。
"""

import json
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Union

import numpy as np

logger = logging.getLogger('rs_geology')


@dataclass
class VectorLayer:
    """轻量矢量层：GeoJSON-like 几何字典列表 + 属性 + CRS。"""
    geometries: List[dict]          # GeoJSON-like 几何字典
    properties: List[dict] = field(default_factory=list)
    crs: str = 'EPSG:4326'


@dataclass
class UnifiedGrid:
    """统一网格模板：范围 + 分辨率 + CRS。"""
    bounds: Tuple[float, float, float, float]   # (minx, miny, maxx, maxy)
    resolution: float                           # 像元大小（与 CRS 单位一致，米或度）
    crs: str = 'EPSG:4326'

    @property
    def width(self) -> int:
        return max(1, int(round((self.bounds[2] - self.bounds[0]) / self.resolution)))

    @property
    def height(self) -> int:
        return max(1, int(round((self.bounds[3] - self.bounds[1]) / self.resolution)))

    @property
    def shape(self) -> Tuple[int, int]:
        return (self.height, self.width)

    def transform(self):
        """返回 rasterio Affine 变换。"""
        import rasterio.transform as rio_tr
        return rio_tr.from_origin(self.bounds[0], self.bounds[3],
                                  self.resolution, self.resolution)

    @classmethod
    def from_raster_file(cls, path: str):
        import rasterio
        with rasterio.open(path) as ds:
            return cls.from_raster_profile(ds.profile,
                                          ds.crs.to_string() if ds.crs else None)

    @classmethod
    def from_raster_profile(cls, profile: dict, crs: Optional[str] = None):
        tr = profile.get('transform') if hasattr(profile, 'get') else profile['transform']
        if tr is None or not hasattr(tr, 'a'):
            raise ValueError("参考栅格缺少地理变换（transform），无法构造统一网格")
        res = abs(tr.a)
        minx = tr.c
        maxy = tr.f
        maxx = minx + tr.a * profile['width']
        miny = maxy + tr.e * profile['height']  # tr.e 为负（北向上）
        crs_str = crs or (profile['crs'].to_string() if profile.get('crs') else 'EPSG:4326')
        return cls(bounds=(minx, miny, maxx, maxy), resolution=res, crs=crs_str)

    @classmethod
    def from_bounds(cls, bounds: Tuple[float, float, float, float],
                   resolution: float, crs: str = 'EPSG:4326'):
        return cls(bounds=tuple(bounds), resolution=resolution, crs=crs)

    @classmethod
    def from_vectors(cls, layers: List[VectorLayer], resolution: float,
                     crs: Optional[str] = None, pad_fraction: float = 0.02):
        """由若干矢量层的包络范围构造网格。"""
        minx = miny = np.inf
        maxx = maxy = -np.inf
        target_crs = crs or layers[0].crs if layers else 'EPSG:4326'
        for lay in layers:
            if not lay.geometries:
                continue
            bx = _layer_bounds(lay)
            minx = min(minx, bx[0]); miny = min(miny, bx[1])
            maxx = max(maxx, bx[2]); maxy = max(maxy, bx[3])
        if not np.isfinite(minx):
            raise ValueError("无法从空矢量构造网格")
        dx = (maxx - minx) * pad_fraction
        dy = (maxy - miny) * pad_fraction
        return cls(bounds=(minx - dx, miny - dy, maxx + dx, maxy + dy),
                   resolution=resolution, crs=target_crs)


def read_vector(path: str, crs_target: Optional[str] = None) -> VectorLayer:
    """
    读取矢量文件（GeoJSON / 带 .crs 的 JSON），返回 VectorLayer。
    若提供 crs_target 且与数据 CRS 不同，且环境有 pyproj，则重投影坐标。
    """
    with open(path, 'r', encoding='utf-8') as f:
        gj = json.load(f)
    feats = gj.get('features', [])
    geoms, props = [], []
    crs = 'EPSG:4326'
    # 兼容旧版 GeoJSON 的 crs 成员
    if isinstance(gj.get('crs'), dict):
        try:
            crs = 'EPSG:' + str(gj['crs']['properties']['name']).split(':')[-1]
        except Exception:
            pass
    for ft in feats:
        g = ft.get('geometry')
        if g is None:
            continue
        geoms.append(g)
        props.append(ft.get('properties', {}) or {})

    if crs_target and crs_target != crs:
        geoms = _reproject_geometries(geoms, crs, crs_target)
        crs = crs_target
    return VectorLayer(geometries=geoms, properties=props, crs=crs)


def _layer_bounds(lay: VectorLayer) -> Tuple[float, float, float, float]:
    minx = miny = np.inf
    maxx = maxy = -np.inf
    for g in lay.geometries:
        for x, y in _iter_coords(g['coordinates']):
            minx = min(minx, x); miny = min(miny, y)
            maxx = max(maxx, x); maxy = max(maxy, y)
    return (minx, miny, maxx, maxy)


def _iter_coords(coords):
    """遍历 GeoJSON 坐标中的 [x, y] 点。"""
    if len(coords) == 0:
        return
    if isinstance(coords[0], (int, float)):
        yield (coords[0], coords[1])
    else:
        for c in coords:
            yield from _iter_coords(c)


def _reproject_geometries(geoms: List[dict], src_crs: str, dst_crs: str) -> List[dict]:
    try:
        from pyproj import Transformer
    except ImportError:
        logger.warning(f"未安装 pyproj，无法将 {src_crs} 重投影到 {dst_crs}，假定已对齐")
        return geoms
    tr = Transformer.from_crs(src_crs, dst_crs, always_xy=True).transform

    def t(coords):
        if isinstance(coords[0], (int, float)):
            x, y = tr(coords[0], coords[1])
            return [x, y]
        return [t(c) for c in coords]

    out = []
    for g in geoms:
        g = dict(g)
        g['coordinates'] = t(g['coordinates'])
        out.append(g)
    return out


def rasterize_vector(layer: VectorLayer, grid: UnifiedGrid,
                    value_field: Optional[str] = None,
                    burn_value: float = 1.0,
                    background: float = 0.0,
                    dtype=np.float32,
                    all_touched: bool = False,
                    priority_field: Optional[str] = None) -> np.ndarray:
    """
    将矢量栅格化为 grid.shape 的证据层。

    Args:
        layer: VectorLayer（已处于 grid.crs；若 CRS 不一致会告警）。
        grid: 统一网格模板。
        value_field: 按属性赋值（分类/连续）；为 None 时统一烧录 burn_value。
        burn_value: value_field 为 None 时的填充值（如矿点/断裂存在性=1）。
        background: 未覆盖像元的填充值（NoData）。
        dtype: 输出数组类型。
        all_touched: 是否所有接触的像元都赋值（面要素建议 True）。
        priority_field: 重叠优先级字段；值越大越晚绘制（覆盖优先）。
    """
    try:
        import rasterio.features as rio_feat
    except ImportError:
        raise ImportError("需要 rasterio: pip install rasterio")

    if layer.crs != grid.crs:
        logger.warning(f"矢量 CRS {layer.crs} 与网格 CRS {grid.crs} 不一致，未重投影则可能错位")

    # 重叠优先级：按 priority_field 升序，值大的最后绘制 → 覆盖优先
    order = list(range(len(layer.geometries)))
    if priority_field:
        order.sort(key=lambda i: float(layer.properties[i].get(priority_field, 0) or 0))

    transform = grid.transform()
    shapes = []
    for i in order:
        geom = layer.geometries[i]
        val = float(layer.properties[i][value_field]) if value_field else float(burn_value)
        shapes.append((geom, val))

    if not shapes:
        logger.warning("栅格化：无有效几何，返回全 background 图层")
        return np.full(grid.shape, background, dtype=dtype)

    arr = rio_feat.rasterize(
        shapes,
        out_shape=grid.shape,
        transform=transform,
        fill=background,
        dtype=dtype,
        all_touched=all_touched,
    )
    logger.info(f"栅格化完成: shape={arr.shape}, 非空像元={int((arr != background).sum())}")
    return arr


def build_evidence_stack(sources: List[Dict], grid: UnifiedGrid,
                         crs_target: Optional[str] = None) -> Dict[str, np.ndarray]:
    """
    批量栅格化多个矢量源为证据层字典。

    sources 元素示例：
      {'name': 'faults',   'path': 'faults.geojson', 'value_field': None,
       'burn_value': 1.0, 'dtype': np.float32, 'priority_field': None,
       'all_touched': False}
      {'name': 'lithology','path': 'litho.json',     'value_field': 'code',
       'dtype': np.int32, 'all_touched': True}
    """
    crs = crs_target or grid.crs
    stack: Dict[str, np.ndarray] = {}
    for src in sources:
        layer = read_vector(src['path'], crs_target=crs)
        arr = rasterize_vector(
            layer, grid,
            value_field=src.get('value_field'),
            burn_value=src.get('burn_value', 1.0),
            dtype=src.get('dtype', np.float32),
            all_touched=src.get('all_touched', False),
            priority_field=src.get('priority_field'),
        )
        stack[src['name']] = arr
        logger.info(f"证据层 '{src['name']}' 生成完成")
    return stack


# ==========================================================================
# 空间邻近性证据（WofE / AHP 直接可用的证据形式）
# ==========================================================================

def distance_transform(mask: np.ndarray, grid: UnifiedGrid,
                       max_distance: Optional[float] = None) -> np.ndarray:
    """
    欧氏距离场：每个像元到最近的"要素像元"的距离（单位 = grid.crs 单位）。

    Args:
        mask: 非零处视为要素（断裂/矿点/接触带栅格化结果）。
        grid: 统一网格（提供分辨率做像元→距离换算）。
        max_distance: 截断距离；超过者取该值（避免远端主导拉伸）。
    """
    try:
        from scipy import ndimage
    except ImportError:
        raise ImportError("距离场需要 scipy: pip install scipy")
    mask = np.asarray(mask)
    if not np.any(mask != 0):
        logger.warning("距离场：掩膜全为空，返回 max_distance/inf 常量层")
        fill = max_distance if max_distance else np.inf
        return np.full(mask.shape, fill, dtype=np.float32)
    dist = ndimage.distance_transform_edt(mask == 0) * float(grid.resolution)
    if max_distance is not None:
        dist = np.minimum(dist, float(max_distance))
    return dist.astype(np.float32)


def proximity_layer(layer: VectorLayer, grid: UnifiedGrid,
                    max_distance: Optional[float] = None,
                    all_touched: bool = True) -> np.ndarray:
    """
    矢量 → 距离证据层（如"距断裂距离""距侵入体距离"）。

    线要素建议 all_touched=True，避免细断裂在栅格化时断线。
    """
    mask = rasterize_vector(layer, grid, burn_value=1.0, background=0.0,
                            dtype=np.uint8, all_touched=all_touched)
    return distance_transform(mask, grid, max_distance=max_distance)


def buffer_zones(dist: np.ndarray, breaks) -> np.ndarray:
    """
    距离场 → 缓冲环带分级（WofE 的累进缓冲区就吃这个）。

    breaks=[500, 1000, 2000] → 0:[0,500] 1:(500,1000] 2:(1000,2000] 3:>2000
    """
    breaks = np.asarray(sorted(float(b) for b in breaks), dtype=float)
    if breaks.size == 0:
        raise ValueError("breaks 不能为空")
    return np.searchsorted(breaks, np.asarray(dist, dtype=float),
                           side='left').astype(np.int32)


def density_layer(layer: VectorLayer, grid: UnifiedGrid, radius: float,
                  all_touched: bool = True, per_unit_area: bool = True) -> np.ndarray:
    """
    要素密度证据层（断裂密度 / 矿点密度）：以 radius 为半径的圆窗统计。

    Args:
        radius: 统计半径，单位 = grid.crs 单位。
        per_unit_area: True 时归一化为"单位面积要素像元数"，便于跨分辨率比较。
    """
    try:
        from scipy import ndimage
    except ImportError:
        raise ImportError("密度统计需要 scipy: pip install scipy")
    mask = rasterize_vector(layer, grid, burn_value=1.0, background=0.0,
                            dtype=np.float32, all_touched=all_touched)
    r_px = max(1, int(round(float(radius) / float(grid.resolution))))
    yy, xx = np.ogrid[-r_px:r_px + 1, -r_px:r_px + 1]
    kernel = ((xx ** 2 + yy ** 2) <= r_px ** 2).astype(np.float32)
    dens = ndimage.convolve(mask, kernel, mode='constant', cval=0.0)
    if per_unit_area:
        window_area = float(kernel.sum()) * (float(grid.resolution) ** 2)
        dens = dens * (float(grid.resolution) ** 2) / window_area
    logger.info(f"密度证据层完成: radius={radius}({r_px}px), max={float(dens.max()):.4g}")
    return dens.astype(np.float32)


def contact_zone(litho: np.ndarray, grid: UnifiedGrid,
                 target_codes: Optional[List] = None,
                 width: Optional[float] = None) -> np.ndarray:
    """
    从岩性/侵入体分类栅格提取"接触带"证据层——矽卡岩型找矿的核心控矿要素。

    Args:
        litho: 岩性代码栅格（rasterize_vector(value_field='code') 的结果）。
        target_codes: 指定侵入体代码；给定时只取这些单元与围岩的接触面，
                      否则取所有不同岩性单元之间的界线。
        width: 接触带宽度（CRS 单位）；给定时把界线向两侧膨胀成带。

    Returns:
        uint8 数组，1=接触带，0=其他。
    """
    litho = np.asarray(litho)
    if target_codes is not None:
        mask = np.isin(litho, np.asarray(target_codes)).astype(np.uint8)
        # 岩体外缘一圈 + 内缘一圈 = 接触面
        edge = np.zeros_like(mask, dtype=bool)
        edge[:-1, :] |= mask[:-1, :] != mask[1:, :]
        edge[1:, :] |= mask[:-1, :] != mask[1:, :]
        edge[:, :-1] |= mask[:, :-1] != mask[:, 1:]
        edge[:, 1:] |= mask[:, :-1] != mask[:, 1:]
    else:
        edge = np.zeros(litho.shape, dtype=bool)
        edge[:-1, :] |= litho[:-1, :] != litho[1:, :]
        edge[1:, :] |= litho[:-1, :] != litho[1:, :]
        edge[:, :-1] |= litho[:, :-1] != litho[:, 1:]
        edge[:, 1:] |= litho[:, :-1] != litho[:, 1:]

    out = edge.astype(np.uint8)
    if width and width > 0:
        dist = distance_transform(out, grid)
        out = (dist <= float(width)).astype(np.uint8)
    logger.info(f"接触带证据层完成: 像元数={int(out.sum())}")
    return out


def save_layer_as_geotiff(arr: np.ndarray, grid: UnifiedGrid,
                          path: str, dtype=None, nodata=None):
    """将证据层保存为 GeoTIFF（保留网格 CRS 与变换），供下游/成图复用。"""
    try:
        import rasterio
    except ImportError:
        raise ImportError("需要 rasterio: pip install rasterio")
    arr = np.asarray(arr)
    if dtype is None:
        dtype = arr.dtype
    transform = grid.transform()  # rasterio Affine
    profile = {
        'driver': 'GTiff',
        'height': arr.shape[0],
        'width': arr.shape[1],
        'count': 1,
        'dtype': np.dtype(dtype).name,
        'crs': grid.crs,
        'transform': transform,
        'nodata': nodata,
    }
    with rasterio.open(path, 'w', **profile) as ds:
        ds.write(arr.astype(dtype), 1)
    logger.info(f"已保存证据层 GeoTIFF: {path}")
    return path
