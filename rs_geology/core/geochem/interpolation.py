# -*- coding: utf-8 -*-
"""
元素地球化学图插值
- 反距离加权（IDW）
- 普通克里金（Ordinary Kriging，基于 pykrige）
- 输出规则网格，便于成图
"""

import numpy as np
import pandas as pd
import logging
from typing import Dict, Optional, Tuple

logger = logging.getLogger('rs_geology')


def idw_interpolation(x: np.ndarray, y: np.ndarray, values: np.ndarray,
                      grid_x: np.ndarray, grid_y: np.ndarray,
                      power: float = 2.0, search_radius: Optional[float] = None) -> np.ndarray:
    """
    反距离加权插值。
    x, y, values: 样本点坐标和值
    grid_x, grid_y: 目标网格的一维坐标
    power: 距离幂次
    search_radius: 搜索半径，None 表示使用所有点
    返回 (len(grid_y), len(grid_x)) 的插值结果。
    """
    xx, yy = np.meshgrid(grid_x, grid_y)
    result = np.full_like(xx, np.nan, dtype=np.float32)

    for i in range(xx.shape[0]):
        for j in range(xx.shape[1]):
            dx = x - xx[i, j]
            dy = y - yy[i, j]
            dist = np.sqrt(dx ** 2 + dy ** 2)

            # 恰好落在采样点上
            exact = dist < 1e-9
            if np.any(exact):
                result[i, j] = float(np.mean(values[exact]))
                continue

            if search_radius is not None:
                within = dist <= search_radius
                if not np.any(within):
                    continue
                dist = dist[within]
                vals = values[within]
            else:
                vals = values

            weights = 1.0 / (dist ** power + 1e-9)
            result[i, j] = float(np.sum(weights * vals) / np.sum(weights))
    return result


def ordinary_kriging(x: np.ndarray, y: np.ndarray, values: np.ndarray,
                     grid_x: np.ndarray, grid_y: np.ndarray,
                     variogram_model: str = 'linear') -> Tuple[np.ndarray, np.ndarray]:
    """
    普通克里金插值（需要 pykrige）。
    返回 (prediction, sigma) 网格。
    """
    try:
        from pykrige.ok import OrdinaryKriging
    except ImportError:
        raise ImportError("Kriging 插值需要 pykrige: pip install pykrige")

    ok = OrdinaryKriging(x, y, values, variogram_model=variogram_model,
                         verbose=False, enable_plotting=False)
    pred, sigma = ok.execute('grid', grid_x, grid_y)
    return pred.astype(np.float32), sigma.astype(np.float32)


def interpolate_element(df: pd.DataFrame, element_col: str,
                        x_col: str = 'X', y_col: str = 'Y',
                        method: str = 'idw', grid_size: Tuple[int, int] = (200, 200),
                        power: float = 2.0, variogram_model: str = 'linear') -> Dict:
    """
    对化探数据中的元素进行空间插值成图。
    返回 {'grid_x', 'grid_y', 'values', 'method', 'sigma'(Kriging)}
    """
    data = df[[x_col, y_col, element_col]].apply(pd.to_numeric, errors='coerce').dropna()
    if len(data) < 3:
        raise ValueError("有效样本点不足 3 个，无法插值")

    x = data[x_col].values
    y = data[y_col].values
    values = data[element_col].values

    x_min, x_max = x.min(), x.max()
    y_min, y_max = y.min(), y.max()
    # 扩展边界 5%
    dx = (x_max - x_min) * 0.05
    dy = (y_max - y_min) * 0.05
    grid_x = np.linspace(x_min - dx, x_max + dx, grid_size[0])
    grid_y = np.linspace(y_min - dy, y_max + dy, grid_size[1])

    if method == 'idw':
        values_grid = idw_interpolation(x, y, values, grid_x, grid_y, power=power)
        return {'grid_x': grid_x, 'grid_y': grid_y, 'values': values_grid,
                'method': 'idw', 'element': element_col}
    elif method == 'kriging':
        pred, sigma = ordinary_kriging(x, y, values, grid_x, grid_y, variogram_model)
        return {'grid_x': grid_x, 'grid_y': grid_y, 'values': pred, 'sigma': sigma,
                'method': 'kriging', 'element': element_col}
    else:
        raise ValueError(f"不支持的插值方法: {method}")
