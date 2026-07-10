# -*- coding: utf-8 -*-
"""微量元素蛛网图 / 原始地幔标准化图。"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional


# 原始地幔标准化值（Sun & McDonough 1989）
PRIMITIVE_MANTLE_SUN_MCDONOUGH = {
    'Cs': 0.019, 'Rb': 0.635, 'Ba': 6.989, 'Th': 0.084, 'U': 0.021,
    'Nb': 0.713, 'Ta': 0.041, 'K': 250.0, 'La': 0.687, 'Ce': 1.775,
    'Pb': 0.150, 'Pr': 0.276, 'Sr': 21.1, 'Nd': 1.354, 'P': 90.0,
    'Sm': 0.444, 'Zr': 11.2, 'Hf': 0.309, 'Ti': 1300.0, 'Eu': 0.168,
    'Gd': 0.596, 'Tb': 0.108, 'Dy': 0.737, 'Y': 4.55, 'Ho': 0.164,
    'Er': 0.479, 'Tm': 0.074, 'Yb': 0.493, 'Lu': 0.074,
}

SPIDER_ORDER = [
    'Cs', 'Rb', 'Ba', 'Th', 'U', 'Nb', 'Ta', 'K', 'La', 'Ce', 'Pb',
    'Pr', 'Sr', 'Nd', 'P', 'Sm', 'Zr', 'Hf', 'Eu', 'Gd', 'Tb', 'Dy',
    'Y', 'Ho', 'Er', 'Tm', 'Yb', 'Lu'
]


def spider_diagram(df: pd.DataFrame,
                   std_name: str = 'Sun & McDonough 1989',
                   element_cols: Optional[List[str]] = None) -> Dict:
    """生成微量元素蛛网图数据。"""
    std = PRIMITIVE_MANTLE_SUN_MCDONOUGH if std_name == 'Sun & McDonough 1989' else {}
    if element_cols is None:
        element_cols = [c for c in SPIDER_ORDER if c in df.columns]

    elements = [c for c in SPIDER_ORDER if c in element_cols and c in std]
    raw = df[[c for c in elements if c in df.columns]].apply(pd.to_numeric, errors='coerce')

    normalized = raw.copy()
    for elem in elements:
        normalized[elem] = normalized[elem] / std[elem]

    return {
        'elements': elements,
        'raw': raw.values,
        'normalized': normalized.values,
        'standard': std_name,
        'standard_values': {e: std[e] for e in elements},
    }
