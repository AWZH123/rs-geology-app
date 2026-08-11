# -*- coding: utf-8 -*-
"""
规范成图：成矿有利度图 / 综合蚀变图 / 证据层概览的论文级制图
================================================================

所有函数返回 matplotlib Figure，便于在 GUI 弹窗或导出 PNG/PDF。
行业规范装饰：色带(colorbar)、比例尺、指北针、经纬网、已知矿点叠加。

依赖：仅 numpy + matplotlib + rasterio（UnifiedGrid.transform 已在 evidence.py 提供）。
"""

import math
from typing import Dict, Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt

_M_PER_DEG = 111320.0  # 1 纬度 ≈ 111.32 km，做经纬度网格的米/度近似


def _set_chinese_font():
    """设置中文字体（幂等，失败则静默）。"""
    try:
        from ..ml.evaluation import _set_chinese_font
        _set_chinese_font()
    except Exception:
        pass


def _crs_is_geographic(crs) -> bool:
    if crs is None:
        return False
    s = str(crs).upper()
    return ('4326' in s) or ('GEOGCS' in s) or ('LATLON' in s)


def _grid_units_per_meter(grid) -> float:
    """1 米对应多少网格单位（像元）。地理 CRS 时为 度/米。"""
    if grid is None:
        return 1.0
    res = float(grid.resolution)
    if _crs_is_geographic(grid.crs):
        return res * _M_PER_DEG
    return res


class _ProfileGrid:
    """把 rasterio Profile/dict 包装为 cartography 所需的统一地理参考接口。"""

    def __init__(self, transform, height, width, crs):
        self._tr = transform
        self._h = int(height)
        self._w = int(width)
        self._crs = crs

    def transform(self):
        return self._tr

    @property
    def resolution(self):
        return abs(float(self._tr.a))

    @property
    def crs(self):
        return self._crs

    @property
    def shape(self):
        return (self._h, self._w)

    @property
    def bounds(self):
        tr = self._tr
        xs = [tr.c, tr.c + self._w * tr.a]
        ys = [tr.f, tr.f + self._h * tr.e]
        return (min(xs), min(ys), max(xs), max(ys))


def _normalize_grid(grid):
    """兼容 UnifiedGrid 与 rasterio Profile/dict 的地理参考。"""
    if grid is None:
        return None
    if hasattr(grid, 'transform') and callable(grid.transform):
        return grid  # 已是 UnifiedGrid
    try:
        if isinstance(grid, dict):
            tr = grid['transform']
            h = grid['height']
            w = grid['width']
            crs = grid.get('crs')
        else:
            tr = grid.get('transform')
            h = grid.get('height')
            w = grid.get('width')
            crs = grid.get('crs')
    except Exception:
        return grid
    if tr is None or h is None or w is None:
        return grid
    return _ProfileGrid(tr, h, w, crs)


def _geo_to_pixel(grid, x: float, y: float) -> Tuple[float, float]:
    """地理 (x, y) -> 像素 (col, row)，与 imshow 的 (row, col) 一致。"""
    tr = grid.transform()
    col, row = ~tr * (float(x), float(y))
    return col, row


def _nice_number(x: float) -> float:
    """返回接近 x 的'漂亮'数字（1/2/5 × 10^k）。"""
    if x <= 0:
        return 1.0
    exp = math.floor(math.log10(x))
    base = 10.0 ** exp
    f = x / base
    nf = 1.0 if f < 1.5 else 2.0 if f < 3.0 else 5.0 if f < 7.0 else 10.0
    return nf * base


def _draw_scale_bar(ax, grid, frac: float = 0.25):
    """在地图左下角画比例尺（基于 grid.resolution 换算真实长度）。"""
    if grid is None:
        return
    h, w = grid.shape
    upm = _grid_units_per_meter(grid)
    width_m = w * upm
    target = _nice_number(width_m * frac)
    bar_px = target / upm
    x0 = w * 0.06
    y0 = h * 0.93
    ax.plot([x0, x0 + bar_px], [y0, y0], color='black', lw=2)
    ax.plot([x0, x0], [y0 - 6, y0 + 6], color='black', lw=2)
    ax.plot([x0 + bar_px / 2, x0 + bar_px / 2], [y0 - 4, y0 + 4], color='black', lw=1.5)
    ax.plot([x0 + bar_px, x0 + bar_px], [y0 - 6, y0 + 6], color='black', lw=2)
    label = f"{target / 1000:.0f} km" if target >= 1000 else f"{target:.0f} m"
    ax.text(x0 + bar_px / 2, y0 + 10, label, ha='center', va='bottom',
            color='black', fontsize=9, fontweight='bold')


def _draw_north_arrow(ax):
    """在右上角画指北针。"""
    x, y = 0.93, 0.95
    ax.annotate('N', xy=(x, y), xycoords='axes fraction', ha='center', va='center',
                fontsize=14, fontweight='bold', color='black')
    ax.annotate('', xy=(x, y - 0.07), xytext=(x, y + 0.01),
                xycoords='axes fraction',
                arrowprops=dict(arrowstyle='-|>', color='black', lw=2))


def _draw_graticule(ax, grid, n_lines: int = 4):
    """画经纬网（仅地理 CRS 有明显意义，但投影 CRS 也按 bounds 画网格线）。"""
    if grid is None:
        return
    minx, miny, maxx, maxy = grid.bounds
    lons = np.linspace(minx, maxx, n_lines + 2)[1:-1]
    for lon in lons:
        top = _geo_to_pixel(grid, lon, maxy)
        bot = _geo_to_pixel(grid, lon, miny)
        ax.plot([top[0], bot[0]], [top[1], bot[1]], color='white', lw=0.7, alpha=0.75)
        ax.text(top[0], top[1] + 6, f"{lon:.3f}", color='white', fontsize=7,
                ha='center', va='bottom')
    lats = np.linspace(miny, maxy, n_lines + 2)[1:-1]
    for lat in lats:
        left = _geo_to_pixel(grid, minx, lat)
        right = _geo_to_pixel(grid, maxx, lat)
        ax.plot([left[0], right[0]], [left[1], right[1]], color='white', lw=0.7, alpha=0.75)
        ax.text(left[0] + 6, left[1], f"{lat:.3f}", color='white', fontsize=7,
                ha='left', va='center')


def _normalize_band(arr: np.ndarray, stretch: str):
    arr = np.asarray(arr, dtype=np.float64)
    if stretch == 'none':
        vmin, vmax = 0.0, 1.0
    else:
        vmin, vmax = np.nanpercentile(arr, [2, 98])
        if not np.isfinite(vmin) or not np.isfinite(vmax) or vmin == vmax:
            vmin, vmax = float(np.nanmin(arr)), float(np.nanmax(arr))
            if vmin == vmax:
                vmin, vmax = 0.0, 1.0
    return np.clip((arr - vmin) / max(vmax - vmin, 1e-9), 0, 1)


def annotate_targets(ax, targets, grid=None):
    """在地图上标注找矿靶区：以编号圆点标出靶区中心（rank 序号），并连线至图例。

    targets: extract_targets 输出（含 'id','rank','cx','cy'）。若 grid 提供，cx/cy
    视为地理坐标并转换为像素；否则视为像素坐标。
    """
    if not targets:
        return
    for t in targets:
        x, y = float(t.get('cx', 0)), float(t.get('cy', 0))
        if grid is not None:
            try:
                x, y = _geo_to_pixel(grid, x, y)
            except Exception:
                pass
        rank = t.get('rank', t.get('id', ''))
        ax.plot(x, y, marker='o', markersize=12, markerfacecolor='none',
                markeredgecolor='gold', markeredgewidth=2.2, zorder=5)
        ax.text(x, y, str(rank), color='gold', fontsize=9, fontweight='bold',
                ha='center', va='center', zorder=6)


def add_target_legend(ax, targets):
    """在地图现有图例上补充靶区编号说明（仅当存在靶区时）。"""
    if not targets:
        return
    handles = [plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='none',
                          markeredgecolor='gold', markersize=10, label=f"靶区 #{t.get('rank', t.get('id',''))}") 
               for t in targets[:6]]
    # 兼容不同 matplotlib 版本：优先用新版属性，回退到旧版
    existing_handles, existing_labels = ax.get_legend_handles_labels()
    if not existing_handles:
        leg = ax.get_legend()
        if leg is not None:
            existing_handles = getattr(leg, 'legend_handles', getattr(leg, 'legendHandles', []))
            existing_labels = [t.get_text() for t in leg.texts]
    ax.legend(handles=existing_handles + handles,
              labels=existing_labels + [h.get_label() for h in handles],
              loc='upper right', fontsize=8, framealpha=0.9)


def make_publication_prospectivity(prob_map: np.ndarray, grid=None,
                                  title: str = '成矿有利度与找矿靶区',
                                  cmap: str = 'jet', deposit_points=None,
                                  targets=None, scale_bar: bool = True,
                                  north_arrow: bool = True,
                                  graticule: bool = True,
                                  overlay=None, overlay_cmap: str = 'gray',
                                  overlay_alpha: float = 0.45) -> plt.Figure:
    """
    论文级成矿有利度图（多子图排版）：
      左：成矿有利度主图（含矿点、靶区编号、比例尺、指北针、经纬网、图例）
      右：有利度概率直方图（标注已知矿点落区占比）

    返回 matplotlib Figure。
    """
    _set_chinese_font()
    if grid is not None:
        grid = _normalize_grid(grid)
    prob_map = np.asarray(prob_map, dtype=np.float64)
    fig = plt.figure(figsize=(12, 6.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[2.2, 1.0], wspace=0.05)

    ax_map = fig.add_subplot(gs[0, 0])
    valid = prob_map[np.isfinite(prob_map)]
    vmin, vmax = (np.nanpercentile(prob_map, [2, 98]) if valid.size else (0.0, 1.0))
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmin == vmax:
        vmin, vmax = 0.0, 1.0
    im = ax_map.imshow(prob_map, cmap=cmap, vmin=vmin, vmax=vmax)
    fig.colorbar(im, ax=ax_map, fraction=0.046, pad=0.04).set_label('成矿有利度')
    if overlay is not None:
        ax_map.imshow(np.asarray(overlay, dtype=np.float64), cmap=overlay_cmap, alpha=overlay_alpha)
    _decorate(ax_map, fig, grid, title, scale_bar, north_arrow, graticule, deposit_points)
    if targets:
        annotate_targets(ax_map, targets, grid=grid)
        add_target_legend(ax_map, targets)

    # 右：直方图
    ax_hist = fig.add_subplot(gs[0, 1])
    vals = valid[valid >= 0]
    if vals.size:
        ax_hist.hist(vals, bins=30, color='steelblue', edgecolor='white')
        ax_hist.set_xlabel('成矿有利度')
        ax_hist.set_ylabel('像元数')
        ax_hist.set_title('有利度分布')
        ax_hist.grid(True, alpha=0.3)
        # 标注已知矿点落入的高概率比例（若有矿点掩膜）
        if deposit_points is not None and grid is not None:
            try:
                high = np.nanmean(prob_map) + np.nanstd(prob_map)
                ax_hist.axvline(high, color='red', ls='--', lw=1.2,
                                label=f'均值+1σ={high:.2f}')
                ax_hist.legend(fontsize=8)
            except Exception:
                pass
    fig.tight_layout()
    return fig


def _decorate(ax, fig, grid, title, scale_bar, north_arrow, graticule, deposit_points):
    """公共装饰：矿点叠加 + 经纬网 + 比例尺 + 指北针 + 标题 + 关轴。"""
    if deposit_points is not None and grid is not None:
        pts = np.asarray(deposit_points, dtype=np.float64).reshape(-1, 2)
        cols, rows = [], []
        for x, y in pts:
            try:
                c, r = _geo_to_pixel(grid, x, y)
                cols.append(c)
                rows.append(r)
            except Exception:
                pass
        if cols:
            ax.plot(cols, rows, linestyle='None', marker='*', color='red',
                    markersize=12, markeredgecolor='white', markeredgewidth=1.2,
                    label='已知矿点')
            ax.legend(loc='upper right', fontsize=8, framealpha=0.9)
    if graticule and grid is not None:
        _draw_graticule(ax, grid)
    if scale_bar and grid is not None:
        _draw_scale_bar(ax, grid)
    if north_arrow:
        _draw_north_arrow(ax)
    ax.set_title(title, fontsize=13, fontweight='bold')
    ax.set_axis_off()


def make_prospectivity_map(prob_map: np.ndarray, grid=None, title: str = '成矿有利度图',
                           cmap: str = 'jet', vmin: Optional[float] = None,
                           vmax: Optional[float] = None, deposit_points=None,
                           scale_bar: bool = True, north_arrow: bool = True,
                           graticule: bool = True, overlay=None,
                           overlay_cmap: str = 'gray', overlay_alpha: float = 0.45,
                           targets=None) -> plt.Figure:
    """
    生成规范成矿有利度图。

    prob_map: 2D 概率/有利度数组（NaN 为 NoData）。
    grid: UnifiedGrid（提供分辨率/CRS/范围，用于比例尺、经纬网、矿点像素定位）。
    deposit_points: (N,2) 地理坐标 (x,y)，叠加为红色星号。
    overlay: 可选灰度叠加层（如断裂/侵入体分布），用于交代控矿要素。
    """
    _set_chinese_font()
    if grid is not None:
        grid = _normalize_grid(grid)
    prob_map = np.asarray(prob_map, dtype=np.float64)
    if vmin is None or vmax is None:
        valid = prob_map[np.isfinite(prob_map)]
        if valid.size:
            vmin, vmax = np.nanpercentile(prob_map, [2, 98])
        else:
            vmin, vmax = 0.0, 1.0
        if not np.isfinite(vmin) or not np.isfinite(vmax) or vmin == vmax:
            vmin, vmax = 0.0, 1.0
    fig, ax = plt.subplots(figsize=(8, 6.5))
    im = ax.imshow(prob_map, cmap=cmap, vmin=vmin, vmax=vmax)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('成矿有利度')
    if overlay is not None:
        ax.imshow(np.asarray(overlay, dtype=np.float64), cmap=overlay_cmap, alpha=overlay_alpha)
    _decorate(ax, fig, grid, title, scale_bar, north_arrow, graticule, deposit_points)
    if targets:
        annotate_targets(ax, targets, grid=grid)
        add_target_legend(ax, targets)
    fig.tight_layout()
    return fig


def make_alteration_composite(red, green, blue, grid=None, title: str = '综合蚀变图',
                              stretch: str = 'percentile', scale_bar: bool = True,
                              north_arrow: bool = True, graticule: bool = True,
                              deposit_points=None, overlay=None,
                              overlay_cmap: str = 'gray', overlay_alpha: float = 0.45) -> plt.Figure:
    """
    生成综合蚀变图（RGB 合成，如 铁染/羟基/粘土）。

    red/green/blue: 三个 2D 数组（通常来自图层树的蚀变指数）。
    stretch: 'percentile'(2/98) 或 'none'。
    """
    _set_chinese_font()
    if red is None or green is None or blue is None:
        raise ValueError("综合蚀变图需要 3 个波段（红/绿/蓝）")
    rgb = np.stack([
        _normalize_band(red, stretch),
        _normalize_band(green, stretch),
        _normalize_band(blue, stretch),
    ], axis=-1)
    fig, ax = plt.subplots(figsize=(8, 6.5))
    ax.imshow(rgb)
    if overlay is not None:
        ax.imshow(np.asarray(overlay, dtype=np.float64), cmap=overlay_cmap, alpha=overlay_alpha)
    _decorate(ax, fig, grid, title, scale_bar, north_arrow, graticule, deposit_points)
    return fig


def make_evidence_overview(layers: Dict[str, np.ndarray], grid=None, title: str = '证据层概览',
                           cmap: str = 'viridis', ncols: int = 3, deposit_points=None,
                           scale_bar: bool = False, north_arrow: bool = False,
                           graticule: bool = False) -> plt.Figure:
    """
    生成证据层概览图（N×M 子图网格，每图带小色带）。

    layers: {名称: 2D 数组}。
    """
    _set_chinese_font()
    items = list(layers.items())
    if not items:
        raise ValueError("证据层字典为空")
    n = len(items)
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.6 * nrows))
    axes = np.atleast_1d(axes).flatten()
    for i, (name, arr) in enumerate(items):
        ax = axes[i]
        a = np.asarray(arr, dtype=np.float64)
        im = ax.imshow(a, cmap=cmap)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set_title(name, fontsize=9)
        ax.set_axis_off()
    for ax in axes[n:]:
        ax.set_axis_off()
    fig.suptitle(title, fontsize=13, fontweight='bold')
    fig.tight_layout()
    return fig


def save_figure_png(fig, path: str, dpi: int = 300):
    """把 Figure 保存为 PNG（dpi 默认 300）。"""
    fig.savefig(path, dpi=dpi, bbox_inches='tight')
    return path
