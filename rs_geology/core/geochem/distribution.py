# -*- coding: utf-8 -*-
"""元素分布直方图与核密度估计。"""

import numpy as np
import pandas as pd
from typing import Dict


def element_distribution(df: pd.DataFrame, element_col: str,
                         bins: int = 50, kde: bool = True) -> Dict:
    """生成元素分布统计。"""
    from scipy.stats import gaussian_kde

    values = pd.to_numeric(df[element_col], errors='coerce').dropna().values
    hist, bin_edges = np.histogram(values, bins=bins)

    result = {
        'element': element_col,
        'hist': hist,
        'bin_edges': bin_edges,
        'mean': float(values.mean()),
        'std': float(values.std()),
        'median': float(np.median(values)),
        'min': float(values.min()),
        'max': float(values.max()),
    }

    if kde and len(values) > 3:
        try:
            density = gaussian_kde(values)
            xs = np.linspace(values.min(), values.max(), 200)
            result['kde_x'] = xs
            result['kde_y'] = density(xs)
        except Exception:
            result['kde_x'] = None
            result['kde_y'] = None

    return result
