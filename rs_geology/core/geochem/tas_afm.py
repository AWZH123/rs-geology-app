# -*- coding: utf-8 -*-
"""TAS 图解（火山岩分类）。"""

import numpy as np
import pandas as pd
from typing import Dict


def tas_diagram(df: pd.DataFrame, sio2_col: str = 'SiO2',
                na2o_col: str = 'Na2O', k2o_col: str = 'K2O') -> Dict:
    """
    TAS 图解数据：SiO2 wt% vs Na2O+K2O wt%。
    返回数据点，分类边界由绘图函数绘制。
    """
    sio2 = pd.to_numeric(df[sio2_col], errors='coerce')
    na2o = pd.to_numeric(df[na2o_col], errors='coerce')
    k2o = pd.to_numeric(df[k2o_col], errors='coerce')
    alk = na2o + k2o

    mask = sio2.notna() & alk.notna()
    return {
        'SiO2': sio2[mask].values,
        'Na2O_K2O': alk[mask].values,
        'label': 'TAS 图解',
    }


def classify_tas(sio2: np.ndarray, alk: np.ndarray) -> np.ndarray:
    """简化的 TAS 岩石命名。"""
    labels = np.full_like(sio2, '未分类', dtype=object)
    labels[(sio2 < 41) & (alk < 7)] = '苦橄岩'
    labels[(sio2 >= 41) & (sio2 < 45) & (alk < 5)] = '玄武岩'
    labels[(sio2 >= 45) & (sio2 < 52) & (alk < 5)] = '玄武岩/安山岩'
    labels[(sio2 >= 52) & (sio2 < 57) & (alk < 5)] = '安山岩'
    labels[(sio2 >= 57) & (sio2 < 63) & (alk < 5)] = '英安岩'
    labels[(sio2 >= 63) & (alk < 7.5)] = '流纹岩'
    labels[(sio2 >= 48) & (sio2 < 53) & (alk >= 5) & (alk < 7)] = '粗面玄武岩'
    labels[(sio2 >= 53) & (sio2 < 57) & (alk >= 5) & (alk < 9)] = '粗安岩'
    labels[(sio2 >= 57) & (sio2 < 63) & (alk >= 5) & (alk < 9)] = '粗面岩'
    labels[(sio2 >= 63) & (alk >= 7.5)] = '碱流岩'
    return labels
