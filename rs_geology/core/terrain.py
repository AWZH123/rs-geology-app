# -*- coding: utf-8 -*-
"""
DEM 衍生要素（地貌计量 / Geomorphometry）
=========================================
从数字高程模型派生成矿预测常用的地形证据层。

对照方案阶段0 模块1 子项3，提供两条线：

**坡面形态线**（控制蚀变保存、露头出露、找矿工作难度）
- `slope`      坡度（Horn 三阶差分，度 / 百分比）
- `aspect`     坡向（度，正北顺时针）
- `hillshade`  晕渲（成图与线性构造判读）
- `curvature`  曲率（Zevenbergen-Thorne，平面/剖面/总曲率）
- `roughness`  地形粗糙度（局部高差，反映构造破碎程度）

**水文线**（水系常沿断裂发育，是构造的间接标志）
- `fill_sinks`         洼地填平（Priority-Flood），保证汇流连通
- `flow_direction`     D8 流向（ESRI 2 的幂次编码）
- `flow_accumulation`  汇水累积量
- `stream_network`     水系提取（累积量阈值）
- `distance_to_stream` 距水系距离（复用证据层距离场）
- `twi`                地形湿度指数

设计约定
- 所有函数接受 2D `np.ndarray`，NaN 视为无数据并在结果中保持 NaN；
- `cellsize` 为像元边长，单位须与高程一致（通常为米）。若 DEM 为经纬度
  坐标，请先投影或用 `degrees_to_meters` 做近似换算，否则坡度无物理意义；
- 仅依赖 numpy + scipy，与 evidence.py 保持同一依赖底线。
"""

import logging
from typing import Dict, Optional, Tuple

import numpy as np

logger = logging.getLogger('rs_geology')

# D8 邻域（ESRI 编码）：dr, dc, code, 距离系数
_D8 = [
    (0, 1, 1, 1.0),            # E
    (1, 1, 2, np.sqrt(2)),     # SE
    (1, 0, 4, 1.0),            # S
    (1, -1, 8, np.sqrt(2)),    # SW
    (0, -1, 16, 1.0),          # W
    (-1, -1, 32, np.sqrt(2)),  # NW
    (-1, 0, 64, 1.0),          # N
    (-1, 1, 128, np.sqrt(2)),  # NE
]


def degrees_to_meters(cellsize_deg: float, latitude: float) -> float:
    """
    经纬度网格的像元边长近似换算为米（用于粗略坡度估算）。

    纬度方向 1° ≈ 111320 m；经度方向按 cos(lat) 收缩。取两者均值作为等效边长。
    严谨做法仍是先投影到 UTM，此函数只用于快速查看。
    """
    lat = np.deg2rad(latitude)
    dy = 111320.0
    dx = 111320.0 * np.cos(lat)
    return float(cellsize_deg * np.sqrt(max(dx, 1e-6) * dy))


def _pad_reflect(dem: np.ndarray) -> np.ndarray:
    """边界反射填充，避免边缘出现虚假陡坡。"""
    return np.pad(dem.astype(np.float64), 1, mode='edge')


def _neighbors(p: np.ndarray):
    """返回 3x3 邻域的 9 个视图：a b c / d e f / g h i（e 为中心）。"""
    return (p[:-2, :-2], p[:-2, 1:-1], p[:-2, 2:],
            p[1:-1, :-2], p[1:-1, 1:-1], p[1:-1, 2:],
            p[2:, :-2], p[2:, 1:-1], p[2:, 2:])


# ==========================================================================
# 坡面形态
# ==========================================================================

def _horn_gradient(dem: np.ndarray, cellsize: float) -> Tuple[np.ndarray, np.ndarray]:
    """Horn (1981) 三阶有限差分，返回 (dz/dx, dz/dy)。dz/dy 为向北为正。"""
    p = _pad_reflect(dem)
    a, b, c, d, e, f, g, h, i = _neighbors(p)
    dzdx = ((c + 2 * f + i) - (a + 2 * d + g)) / (8.0 * cellsize)
    dzdy = ((g + 2 * h + i) - (a + 2 * b + c)) / (8.0 * cellsize)
    return dzdx, -dzdy  # 行号向下增大，取负使"向北为正"


def slope(dem: np.ndarray, cellsize: float = 30.0,
          units: str = 'degree', z_factor: float = 1.0) -> np.ndarray:
    """
    坡度。

    Args:
        dem: 高程数组（NaN 为无数据）。
        cellsize: 像元边长（与高程同单位，通常米）。
        units: 'degree' | 'percent' | 'radian'。
        z_factor: 高程缩放因子（高程与平面单位不一致时使用）。
    """
    dem = np.asarray(dem, dtype=np.float64)
    dzdx, dzdy = _horn_gradient(dem * z_factor, cellsize)
    rise_run = np.sqrt(dzdx ** 2 + dzdy ** 2)
    if units == 'percent':
        out = rise_run * 100.0
    elif units == 'radian':
        out = np.arctan(rise_run)
    else:
        out = np.degrees(np.arctan(rise_run))
    out[np.isnan(dem)] = np.nan
    return out.astype(np.float32)


def aspect(dem: np.ndarray, cellsize: float = 30.0,
           flat_value: float = -1.0) -> np.ndarray:
    """
    坡向：最陡下降方向的罗盘方位角（度，正北=0，顺时针增大）。平地返回 flat_value。

    推导：设 p=dz/dx（东为正）、q=dz/dy（北为正），则下坡方向在
    (东, 北) 平面的分量为 (-p, -q)，方位角 = atan2(东分量, 北分量)。
    """
    dem = np.asarray(dem, dtype=np.float64)
    p, q = _horn_gradient(dem, cellsize)
    asp = np.degrees(np.arctan2(-p, -q)) % 360.0
    flat = (np.abs(p) < 1e-12) & (np.abs(q) < 1e-12)
    asp[flat] = flat_value
    asp[np.isnan(dem)] = np.nan
    return asp.astype(np.float32)


def hillshade(dem: np.ndarray, cellsize: float = 30.0,
              azimuth: float = 315.0, altitude: float = 45.0,
              z_factor: float = 1.0) -> np.ndarray:
    """
    晕渲图（0~255）。默认西北方向光照——地学制图惯例，避免地形反相错觉。

    用曲面法向量与光线方向的点积计算，避免方位角约定混淆：
      法向量 n ∝ (-p, -q, 1)
      光线   L = (cos h·sin A, cos h·cos A, sin h)   A=方位角(顺时针自北), h=高度角
      亮度   = max(0, n·L)
    """
    dem = np.asarray(dem, dtype=np.float64)
    p, q = _horn_gradient(dem * z_factor, cellsize)
    a = np.deg2rad(azimuth)
    hgt = np.deg2rad(altitude)
    lx, ly, lz = np.cos(hgt) * np.sin(a), np.cos(hgt) * np.cos(a), np.sin(hgt)
    norm = np.sqrt(p ** 2 + q ** 2 + 1.0)
    hs = (-p * lx - q * ly + lz) / norm
    hs = np.clip(hs, 0.0, 1.0) * 255.0
    hs[np.isnan(dem)] = np.nan
    return hs.astype(np.float32)


def curvature(dem: np.ndarray, cellsize: float = 30.0) -> Dict[str, np.ndarray]:
    """
    Zevenbergen & Thorne (1987) 曲率。

    Returns:
        {'profile': 剖面曲率（沿坡向，负=凸坡加速侵蚀），
         'plan':    平面曲率（垂直坡向，负=汇流谷地），
         'total':   总曲率}
    正负号采用 ArcGIS 惯例：profile 正值为凹（减速沉积），plan 正值为脊。
    """
    dem = np.asarray(dem, dtype=np.float64)
    p = _pad_reflect(dem)
    z1, z2, z3, z4, z5, z6, z7, z8, z9 = _neighbors(p)
    L = float(cellsize)
    D = ((z4 + z6) / 2.0 - z5) / L ** 2
    E = ((z2 + z8) / 2.0 - z5) / L ** 2
    F = (z3 + z7 - z1 - z9) / (4.0 * L ** 2)
    G = (z6 - z4) / (2.0 * L)
    H = (z8 - z2) / (2.0 * L)

    denom_p = (G ** 2 + H ** 2)
    with np.errstate(invalid='ignore', divide='ignore'):
        prof = -2.0 * (D * G ** 2 + E * H ** 2 + F * G * H) / np.where(denom_p == 0, np.nan, denom_p)
        plan = 2.0 * (D * H ** 2 + E * G ** 2 - F * G * H) / np.where(denom_p == 0, np.nan, denom_p)
    prof = np.nan_to_num(prof, nan=0.0, posinf=0.0, neginf=0.0)
    plan = np.nan_to_num(plan, nan=0.0, posinf=0.0, neginf=0.0)
    total = -2.0 * (D + E)

    nan_mask = np.isnan(dem)
    for arr in (prof, plan, total):
        arr[nan_mask] = np.nan
    return {'profile': prof.astype(np.float32),
            'plan': plan.astype(np.float32),
            'total': total.astype(np.float32)}


def roughness(dem: np.ndarray, window: int = 3) -> np.ndarray:
    """
    地形粗糙度：窗口内最大高差。构造破碎带常表现为局部粗糙度升高。
    """
    from scipy import ndimage
    dem = np.asarray(dem, dtype=np.float64)
    filled = np.where(np.isnan(dem), np.nanmean(dem), dem)
    mx = ndimage.maximum_filter(filled, size=window, mode='nearest')
    mn = ndimage.minimum_filter(filled, size=window, mode='nearest')
    out = (mx - mn)
    out[np.isnan(dem)] = np.nan
    return out.astype(np.float32)


# ==========================================================================
# 水文分析
# ==========================================================================

def fill_sinks(dem: np.ndarray, epsilon: float = 1e-4) -> np.ndarray:
    """
    Priority-Flood 洼地填平（Barnes et al., 2014）。

    不填平洼地则汇流会在伪洼地处中断，水系提取会碎成片段。
    epsilon 为每步微小抬升，保证填平后的平台仍有向外的坡降。
    """
    import heapq
    dem = np.asarray(dem, dtype=np.float64)
    h, w = dem.shape
    nan_mask = np.isnan(dem)
    work = np.where(nan_mask, np.inf, dem)

    filled = np.full((h, w), np.inf)
    closed = np.zeros((h, w), dtype=bool)
    pq = []

    # 边界（含 NaN 邻接处）入队作为出流口
    for r in range(h):
        for c in (0, w - 1):
            if not nan_mask[r, c]:
                heapq.heappush(pq, (work[r, c], r, c))
                closed[r, c] = True
                filled[r, c] = work[r, c]
    for c in range(w):
        for r in (0, h - 1):
            if not nan_mask[r, c] and not closed[r, c]:
                heapq.heappush(pq, (work[r, c], r, c))
                closed[r, c] = True
                filled[r, c] = work[r, c]
    # NaN 区域视为已处理，其邻居可作为出流口
    rs, cs = np.where(nan_mask)
    for r, c in zip(rs.tolist(), cs.tolist()):
        closed[r, c] = True
        for dr, dc, _, _ in _D8:
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w and not closed[nr, nc]:
                closed[nr, nc] = True
                filled[nr, nc] = work[nr, nc]
                heapq.heappush(pq, (work[nr, nc], nr, nc))

    while pq:
        z, r, c = heapq.heappop(pq)
        for dr, dc, _, _ in _D8:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < h and 0 <= nc < w) or closed[nr, nc]:
                continue
            closed[nr, nc] = True
            nz = max(work[nr, nc], z + epsilon)
            filled[nr, nc] = nz
            heapq.heappush(pq, (nz, nr, nc))

    filled[nan_mask] = np.nan
    n_filled = int(np.nansum(filled > dem + 1e-9))
    logger.info(f"洼地填平完成：抬升像元 {n_filled}")
    return filled.astype(np.float32)


def flow_direction(dem: np.ndarray, cellsize: float = 30.0,
                   already_filled: bool = False) -> np.ndarray:
    """
    D8 单流向（ESRI 编码：1=E,2=SE,4=S,8=SW,16=W,32=NW,64=N,128=NE）。
    无下游（洼地中心或边界外流）记 0。
    """
    dem = np.asarray(dem, dtype=np.float64)
    if not already_filled:
        dem = np.asarray(fill_sinks(dem), dtype=np.float64)
    h, w = dem.shape
    best_drop = np.full((h, w), -np.inf)
    code = np.zeros((h, w), dtype=np.int32)
    center = dem

    for dr, dc, cd, dist in _D8:
        shifted = np.full((h, w), np.nan)
        r0, r1 = max(0, dr), min(h, h + dr)
        c0, c1 = max(0, dc), min(w, w + dc)
        shifted[r0 - dr:r1 - dr, c0 - dc:c1 - dc] = dem[r0:r1, c0:c1]
        drop = (center - shifted) / (dist * cellsize)
        better = np.greater(drop, best_drop, where=~np.isnan(drop),
                            out=np.zeros((h, w), dtype=bool)) & (drop > 0)
        best_drop = np.where(better, drop, best_drop)
        code = np.where(better, cd, code)

    code[np.isnan(dem)] = 0
    return code


def flow_accumulation(dem: np.ndarray, cellsize: float = 30.0,
                      fdir: Optional[np.ndarray] = None,
                      already_filled: bool = False) -> np.ndarray:
    """
    D8 汇水累积量（单位：上游像元个数，自身计 1）。

    按填平后高程降序推流，保证每个像元被处理时上游贡献已就绪。
    """
    dem_in = np.asarray(dem, dtype=np.float64)
    filled = dem_in if already_filled else np.asarray(fill_sinks(dem_in), dtype=np.float64)
    if fdir is None:
        fdir = flow_direction(filled, cellsize, already_filled=True)

    h, w = filled.shape
    acc = np.ones((h, w), dtype=np.float64)
    valid = ~np.isnan(filled)
    acc[~valid] = np.nan

    # 预计算每个像元的下游平坐标
    receiver = np.full(h * w, -1, dtype=np.int64)
    code_map = {cd: (dr, dc) for dr, dc, cd, _ in _D8}
    rr, cc = np.nonzero(valid & (fdir != 0))
    codes = fdir[rr, cc]
    for cd, (dr, dc) in code_map.items():
        sel = codes == cd
        if not np.any(sel):
            continue
        nr = rr[sel] + dr
        nc = cc[sel] + dc
        inside = (nr >= 0) & (nr < h) & (nc >= 0) & (nc < w)
        receiver[(rr[sel] * w + cc[sel])[inside]] = (nr * w + nc)[inside]

    # 高程降序处理
    flat_elev = np.where(valid, filled, -np.inf).ravel()
    order = np.argsort(flat_elev)[::-1]
    acc_flat = acc.ravel()
    for idx in order:
        if flat_elev[idx] == -np.inf:
            continue
        tgt = receiver[idx]
        if tgt >= 0:
            acc_flat[tgt] += acc_flat[idx]

    out = acc_flat.reshape(h, w)
    out[~valid] = np.nan
    logger.info(f"汇水累积完成：max={np.nanmax(out):.0f} 像元")
    return out.astype(np.float32)


def stream_network(acc: np.ndarray, threshold: Optional[float] = None,
                   percentile: float = 99.0) -> np.ndarray:
    """
    由汇水累积量提取水系。

    threshold 为累积量阈值（上游像元数）；不给则按 percentile 自动取分位数。
    阈值越小水系越密——实际工作中需结合地形图目视调参。
    """
    acc = np.asarray(acc, dtype=np.float64)
    if threshold is None:
        threshold = float(np.nanpercentile(acc, percentile))
    net = (acc >= threshold) & ~np.isnan(acc)
    logger.info(f"水系提取：阈值={threshold:.1f}，水系像元={int(net.sum())}")
    return net.astype(np.uint8)


def distance_to_stream(net: np.ndarray, cellsize: float = 30.0,
                       max_distance: Optional[float] = None) -> np.ndarray:
    """
    距水系距离（单位与 cellsize 一致）。水系常沿断裂发育，该层是构造的间接证据。
    """
    from scipy import ndimage
    net = np.asarray(net)
    if not np.any(net != 0):
        logger.warning("距水系距离：水系为空，返回常量层")
        fill = max_distance if max_distance else np.inf
        return np.full(net.shape, fill, dtype=np.float32)
    dist = ndimage.distance_transform_edt(net == 0) * float(cellsize)
    if max_distance is not None:
        dist = np.minimum(dist, float(max_distance))
    return dist.astype(np.float32)


def twi(acc: np.ndarray, slope_deg: np.ndarray, cellsize: float = 30.0) -> np.ndarray:
    """
    地形湿度指数 TWI = ln(a / tanβ)，a 为单位等高线长度的汇水面积。

    高 TWI 指示汇水洼地——既是水系/断裂的指示，也影响次生晕的搬运富集。
    """
    acc = np.asarray(acc, dtype=np.float64)
    slope_deg = np.asarray(slope_deg, dtype=np.float64)
    a = (acc + 1.0) * float(cellsize)          # 单位等高线长度的汇水面积
    tanb = np.tan(np.deg2rad(np.maximum(slope_deg, 0.1)))  # 下限避免除零
    with np.errstate(invalid='ignore', divide='ignore'):
        out = np.log(a / tanb)
    out[np.isnan(acc) | np.isnan(slope_deg)] = np.nan
    return out.astype(np.float32)


# ==========================================================================
# 一键管线
# ==========================================================================

def dem_derivatives(dem: np.ndarray, cellsize: float = 30.0,
                    stream_percentile: float = 99.0,
                    max_stream_distance: Optional[float] = None,
                    include: Optional[list] = None) -> Dict[str, np.ndarray]:
    """
    一次性生成成矿预测常用的 DEM 衍生证据层。

    Args:
        include: 需要的图层名子集；None 表示全部。可选：
                 slope / aspect / hillshade / profile_curv / plan_curv /
                 roughness / flow_acc / stream / dist_stream / twi
    Returns:
        {图层名: 2D ndarray}，全部与输入 DEM 同形。
    """
    dem = np.asarray(dem, dtype=np.float64)
    want = set(include) if include else None

    def need(k):
        return want is None or k in want

    out: Dict[str, np.ndarray] = {}
    slp = slope(dem, cellsize)
    if need('slope'):
        out['slope'] = slp
    if need('aspect'):
        out['aspect'] = aspect(dem, cellsize)
    if need('hillshade'):
        out['hillshade'] = hillshade(dem, cellsize)
    if need('profile_curv') or need('plan_curv'):
        cur = curvature(dem, cellsize)
        if need('profile_curv'):
            out['profile_curv'] = cur['profile']
        if need('plan_curv'):
            out['plan_curv'] = cur['plan']
    if need('roughness'):
        out['roughness'] = roughness(dem)

    hydro_needed = any(need(k) for k in ('flow_acc', 'stream', 'dist_stream', 'twi'))
    if hydro_needed:
        filled = np.asarray(fill_sinks(dem), dtype=np.float64)
        acc = flow_accumulation(filled, cellsize, already_filled=True)
        if need('flow_acc'):
            out['flow_acc'] = acc
        net = stream_network(acc, percentile=stream_percentile)
        if need('stream'):
            out['stream'] = net
        if need('dist_stream'):
            out['dist_stream'] = distance_to_stream(net, cellsize,
                                                    max_distance=max_stream_distance)
        if need('twi'):
            out['twi'] = twi(acc, slp, cellsize)

    logger.info(f"DEM 衍生要素完成：{list(out.keys())}")
    return out
