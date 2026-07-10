# -*- coding: utf-8 -*-
"""模拟遥感数据生成（用于教学演示和测试）。"""

import numpy as np
from typing import Dict, Tuple


def generate_simulated_rs_data(size: int = 256) -> Tuple[Dict[str, np.ndarray], np.ndarray, Dict]:
    """生成模拟 Landsat 8 OLI 多光谱数据 + 真实地物标签。"""
    rng = np.random.default_rng(42)
    x = np.linspace(0, 10, size)
    y = np.linspace(0, 10, size)
    X, Y = np.meshgrid(x, y)

    base = 0.20 + 0.05 * np.sin(X) * np.cos(Y)
    alteration = ((X - 5) ** 2 + (Y - 5) ** 2 < 1.5 ** 2) | \
                 ((X - 2) ** 2 + (Y - 7) ** 2 < 1.0 ** 2)
    vegetation = (Y > 8) | ((X > 8) & (Y < 3))
    water = (X < 1.5) & (Y < 1.5)

    def noise(s):
        return rng.normal(0, s, X.shape)

    B2 = base + noise(0.01)
    B3 = base + 0.02 + noise(0.01)
    B4 = base + 0.03 + noise(0.01)
    B5 = base + 0.05 + noise(0.01)
    B6 = base + 0.08 + noise(0.015)
    B7 = base + 0.06 + noise(0.015)

    B2[alteration] += 0.05
    B3[alteration] += 0.08
    B4[alteration] += 0.15
    B6[alteration] += 0.12
    B7[alteration] -= 0.08

    B4[vegetation] -= 0.03
    B5[vegetation] += 0.25
    B6[vegetation] += 0.05
    B7[vegetation] += 0.04

    for b in [B2, B3, B4, B5, B6, B7]:
        b[water] = 0.03

    bands = {
        'B2': B2.astype(np.float32),
        'B3': B3.astype(np.float32),
        'B4': B4.astype(np.float32),
        'B5': B5.astype(np.float32),
        'B6': B6.astype(np.float32),
        'B7': B7.astype(np.float32),
    }

    truth = np.zeros_like(X, dtype=np.uint8)
    truth[alteration] = 1
    truth[vegetation] = 2
    truth[water] = 3

    profile = {
        'driver': 'GTiff',
        'height': size,
        'width': size,
        'count': 6,
        'dtype': np.float32,
        'crs': None,
        'transform': None,
    }
    return bands, truth, profile
