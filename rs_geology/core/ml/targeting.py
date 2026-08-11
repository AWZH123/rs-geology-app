# -*- coding: utf-8 -*-
"""
找矿靶区圈定与排序（科研最终交付物）
====================================
把成矿有利度图按阈值提取连通区，过滤过小区域，按概率/面积等排序，
输出可直接写入论文/野外验证的「靶区表」（编号、中心坐标、面积、均值/最大概率、排名）。
"""

from typing import Dict, List, Optional

import numpy as np
from scipy.ndimage import label, generate_binary_structure


def _pixel_area_m2(grid) -> Optional[float]:
    """单个像元的地面面积（m^2）；地理坐标按 111000 m/° 近似。无网格返回 None。"""
    if grid is None:
        return None
    aff = grid.transform()
    res_x = abs(aff.a)
    res_y = abs(aff.e)
    crs = getattr(grid, 'crs', None) or ''
    if '4326' in str(crs):
        res_x *= 111000.0
        res_y *= 111000.0
    return res_x * res_y


def _geo_of_pixel(grid, row, col):
    """像元中心 (row, col) → 地理坐标 (x, y)。无网格返回 (col, row)。"""
    if grid is None:
        return float(col), float(row)
    aff = grid.transform()
    x, y = aff * (col + 0.5, row + 0.5)
    return float(x), float(y)


def extract_targets(prob_map: np.ndarray,
                    grid=None,
                    threshold: float = 0.7,
                    min_area_px: int = 5,
                    connectivity: int = 2) -> List[Dict]:
    """
    从有利度图提取连通靶区。

    返回 list[dict]（未排序），每项含：
        id, cx, cy（地理或像素中心）, cx_px, cy_px（像素中心）,
        area_px, area_km2（可能 None）, mean_prob, max_prob
    """
    prob = np.asarray(prob_map, dtype=np.float64)
    valid = ~np.isnan(prob)
    mask = (prob >= threshold) & valid

    structure = generate_binary_structure(2, connectivity)
    labels, n = label(mask, structure=structure)

    area_m2 = _pixel_area_m2(grid)
    targets = []
    for i in range(1, n + 1):
        m = labels == i
        a = int(m.sum())
        if a < min_area_px:
            continue
        rows, cols = np.where(m)
        r0, c0 = float(rows.mean()), float(cols.mean())
        gx, gy = _geo_of_pixel(grid, r0, c0)
        area_km2 = (a * area_m2 / 1e6) if area_m2 is not None else None
        targets.append({
            'id': i,
            'cx': gx, 'cy': gy,
            'cx_px': c0, 'cy_px': r0,
            'area_px': a,
            'area_km2': area_km2,
            'mean_prob': float(prob[m].mean()),
            'max_prob': float(prob[m].max()),
        })
    return targets


def rank_targets(targets: List[Dict],
                 method: str = 'mean_prob',
                 ascending: bool = False) -> List[Dict]:
    """对靶区排序并写入 rank（1 为最优）。"""
    key = {
        'mean_prob': lambda t: t['mean_prob'],
        'max_prob': lambda t: t['max_prob'],
        'area': lambda t: t['area_px'],
        'score': lambda t: t['mean_prob'] * np.log1p(t['area_px']),
    }.get(method, lambda t: t['mean_prob'])
    ordered = sorted(targets, key=key, reverse=not ascending)
    for rank, t in enumerate(ordered, start=1):
        t['rank'] = rank
    return ordered


def targets_to_csv(targets: List[Dict], path: str) -> str:
    """把靶区表写为 CSV（含排名/中心坐标/面积/概率）。"""
    import csv
    cols = ['rank', 'id', 'cx', 'cy', 'area_px', 'area_km2', 'mean_prob', 'max_prob']
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore')
        w.writeheader()
        for t in targets:
            row = dict(t)
            if row.get('area_km2') is not None:
                row['area_km2'] = f"{row['area_km2']:.4f}"
            row['mean_prob'] = f"{row['mean_prob']:.4f}"
            row['max_prob'] = f"{row['max_prob']:.4f}"
            w.writerow(row)
    return path


def plot_targets(prob_map: np.ndarray,
                 targets: List[Dict],
                 grid=None,
                 deposit_points=None,
                 threshold: float = 0.7,
                 title: str = '找矿靶区圈定与排序') -> 'plt.Figure':
    """绘制有利度图 + 阈值等值线 + 靶区编号标注。"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from .evaluation import _set_chinese_font
    _set_chinese_font()

    prob = np.asarray(prob_map, dtype=np.float64)
    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(np.ma.masked_invalid(prob), cmap='jet')
    fig.colorbar(im, ax=ax, fraction=0.046)
    ax.contour(prob, levels=[threshold], colors='k', linewidths=1.2)
    for t in targets:
        ax.plot(t['cx_px'], t['cy_px'], 'wo', markersize=8)
        ax.text(t['cx_px'], t['cy_px'], str(t.get('rank', t['id'])),
                color='white', ha='center', va='center', fontsize=9, fontweight='bold')
    if deposit_points is not None and len(deposit_points):
        pts = np.asarray(deposit_points, dtype=np.float64)
        if grid is not None and pts.shape[1] == 2:
            aff = grid.transform()
            cols = (pts[:, 0] - aff.c) / aff.a - 0.5
            rows = (pts[:, 1] - aff.f) / aff.e - 0.5
            ax.plot(cols, rows, 'r*', markersize=11, label='已知矿点')
        else:
            ax.plot(pts[:, 0], pts[:, 1], 'r*', markersize=11, label='已知矿点')
        ax.legend(loc='upper right')
    ax.set_title(title)
    fig.tight_layout()
    return fig
