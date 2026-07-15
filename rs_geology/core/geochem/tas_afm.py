# -*- coding: utf-8 -*-
"""TAS 图解（火山岩分类）。"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple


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


def _point_in_polygon(x: float, y: float, polygon: List[Tuple[float, float]]) -> bool:
    """射线法判断点是否在多边形内。"""
    inside = False
    n = len(polygon)
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi):
            inside = not inside
        j = i
    return inside


# 基于 Le Maitre et al. (2002) 的简化 TAS 分区（多边形近似）
TAS_POLYGONS = {
    '苦橄岩': [(35, 0), (41, 0), (41, 7), (35, 7)],
    '玄武岩': [(41, 0), (45, 0), (45, 5), (41, 3)],
    '安山岩': [(52, 0), (57, 0), (57, 5.9), (52, 7)],
    '英安岩': [(57, 0), (63, 0), (63, 7.5), (57, 5.9)],
    '流纹岩': [(63, 0), (77, 0), (77, 12), (63, 7.5)],
    '粗面玄武岩': [(45, 5), (52, 7), (48, 11), (41, 7), (41, 3)],
    '玄武质粗面安山岩': [(45, 5), (52, 7), (53, 9), (49, 11.5), (45, 9)],
    '粗面安山岩': [(52, 7), (57, 5.9), (57, 11.7), (53, 9)],
    '粗面岩': [(57, 5.9), (63, 7.5), (63, 13.5), (57, 11.7)],
    '碱流岩': [(63, 7.5), (77, 12), (77, 20), (63, 13.5)],
    '响岩质碱玄岩': [(41, 7), (45, 9), (41, 11)],
    '碱玄岩': [(41, 3), (45, 5), (45, 9), (41, 11)],
}


def classify_tas_complete(sio2: np.ndarray, alk: np.ndarray) -> np.ndarray:
    """
    更完整的 TAS 分类，使用多边形分区。
    未落在任何分区内的点返回 '未分类'。
    """
    labels = np.full_like(sio2, '未分类', dtype=object)
    for i in range(len(sio2)):
        x, y = float(sio2[i]), float(alk[i])
        if not (np.isfinite(x) and np.isfinite(y)):
            continue
        for name, poly in TAS_POLYGONS.items():
            if _point_in_polygon(x, y, poly):
                labels[i] = name
                break
    return labels


def tas_classify_df(df: pd.DataFrame, sio2_col: str = 'SiO2',
                    na2o_col: str = 'Na2O', k2o_col: str = 'K2O',
                    complete: bool = True) -> pd.DataFrame:
    """
    对 DataFrame 进行 TAS 分类，返回带分类列的 DataFrame。
    """
    sio2 = pd.to_numeric(df[sio2_col], errors='coerce').values
    alk = pd.to_numeric(df[na2o_col], errors='coerce').values + \
          pd.to_numeric(df[k2o_col], errors='coerce').values
    classifier = classify_tas_complete if complete else classify_tas
    df = df.copy()
    df['TAS_分类'] = classifier(sio2, alk)
    return df
