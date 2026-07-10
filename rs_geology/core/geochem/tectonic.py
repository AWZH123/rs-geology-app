# -*- coding: utf-8 -*-
"""
岩浆岩构造环境判别图解
包括 Pearce 蛛网图、Nb-Y、Rb-(Y+Nb)、Ta-Yb 等经典判别图。

参考:
- Pearce & Cann (1973), Earth Planet. Sci. Lett.
- Pearce et al. (1984), J. Petrol.
- Meschede (1986), Geology.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional


def _safe_numeric(df: pd.DataFrame, col: str) -> pd.Series:
    """安全转换为数值序列。"""
    if col not in df.columns:
        return pd.Series(np.nan, index=df.index)
    return pd.to_numeric(df[col], errors='coerce')


def pearce_spider_data(df: pd.DataFrame,
                       elements: Optional[List[str]] = None,
                       normalize: str = 'MORB') -> Dict:
    """
    准备 Pearce 微量元素蛛网图数据。
    normalize: 'MORB' 或 'primitive_mantle'。
    """
    if elements is None:
        elements = ['Rb', 'Ba', 'Th', 'K', 'Nb', 'La', 'Ce', 'Sr', 'Nd', 'P',
                    'Zr', 'Hf', 'Sm', 'Ti', 'Y', 'Yb']

    # MORB 标准化值（Sun & McDonough 1989 近似）
    morb_values = {
        'Rb': 2.3, 'Ba': 57, 'Th': 0.3, 'K': 1500, 'Nb': 3.5, 'La': 3.7,
        'Ce': 11.5, 'Sr': 130, 'Nd': 9.0, 'P': 510, 'Zr': 74, 'Hf': 2.0,
        'Sm': 2.8, 'Ti': 7600, 'Y': 28, 'Yb': 3.0,
    }
    pm_values = {
        'Rb': 0.64, 'Ba': 6.99, 'Th': 0.084, 'K': 240, 'Nb': 0.71, 'La': 0.69,
        'Ce': 1.78, 'Sr': 21.1, 'Nd': 1.36, 'P': 66, 'Zr': 11.2, 'Hf': 0.31,
        'Sm': 0.44, 'Ti': 1300, 'Y': 4.6, 'Yb': 0.49,
    }
    std = morb_values if normalize == 'MORB' else pm_values

    result = {'elements': [], 'normalized': [], 'normalize': normalize}
    for elem in elements:
        if elem not in df.columns:
            continue
        vals = _safe_numeric(df, elem)
        if vals.notna().sum() == 0:
            continue
        result['elements'].append(elem)
        norm_vals = vals / std.get(elem, 1.0)
        result['normalized'].append(norm_vals.values)

    result['normalized'] = np.array(result['normalized']).T
    return result


def nb_y_discrimination(df: pd.DataFrame,
                        nb_col: str = 'Nb',
                        y_col: str = 'Y') -> Dict:
    """
    Pearce & Cann (1973) Nb-Y 玄武岩构造判别。
    返回数据点和分类标签。
    """
    nb = _safe_numeric(df, nb_col)
    y = _safe_numeric(df, y_col)
    mask = nb.notna() & y.notna()

    labels = np.full(len(df), '未分类', dtype=object)
    # 简化分区（对数坐标）
    nb_v = nb[mask].values
    y_v = y[mask].values
    idx = df.index[mask]

    for i, (n, yy) in enumerate(zip(nb_v, y_v)):
        if n < 0.1 or yy < 0.1:
            continue
        if n > yy * 1.5:
            labels[idx[i]] = '板内碱性'
        elif n > yy * 0.5:
            labels[idx[i]] = '板内拉斑/火山弧'
        else:
            labels[idx[i]] = '正常洋中脊'

    return {
        'Nb': nb_v,
        'Y': y_v,
        'labels': labels[mask],
        'mask': mask,
    }


def rb_yb_ta_discrimination(df: pd.DataFrame,
                            rb_col: str = 'Rb',
                            yb_col: str = 'Yb',
                            ta_col: str = 'Ta') -> Dict:
    """
    Pearce et al. (1984) Rb-Yb+Ta 花岗岩构造判别。
    """
    rb = _safe_numeric(df, rb_col)
    yb = _safe_numeric(df, yb_col)
    ta = _safe_numeric(df, ta_col)
    x = yb + ta
    mask = rb.notna() & x.notna() & (x > 0)

    labels = np.full(len(df), '未分类', dtype=object)
    rb_v = rb[mask].values
    x_v = x[mask].values
    idx = df.index[mask]

    for i, (r, xx) in enumerate(zip(rb_v, x_v)):
        if r > xx * 5 + 10:
            labels[idx[i]] = '同碰撞'
        elif r > xx * 0.5 + 10:
            labels[idx[i]] = '火山弧'
        elif r < xx * 0.2 + 5:
            labels[idx[i]] = '洋中脊'
        else:
            labels[idx[i]] = '板内'

    return {
        'Rb': rb_v,
        'Yb_Ta': x_v,
        'labels': labels[mask],
        'mask': mask,
    }


def nb_y_rb_discrimination(df: pd.DataFrame,
                           nb_col: str = 'Nb',
                           y_col: str = 'Y',
                           rb_col: str = 'Rb') -> Dict:
    """
    Meschede (1986) Nb-Y-Rb/30 三角判别（需重算为 100%）。
    """
    nb = _safe_numeric(df, nb_col)
    y = _safe_numeric(df, y_col)
    rb = _safe_numeric(df, rb_col) / 30.0
    total = nb + y + rb
    mask = total.notna() & (total > 0)

    nb_n = (nb / total)[mask].values * 100
    y_n = (y / total)[mask].values * 100
    rb_n = (rb / total)[mask].values * 100

    return {
        'Nb': nb_n,
        'Y': y_n,
        'Rb30': rb_n,
        'mask': mask,
    }


def ta_yb_discrimination(df: pd.DataFrame,
                         ta_col: str = 'Ta',
                         yb_col: str = 'Yb') -> Dict:
    """
    Pearce (1982) Ta-Yb 花岗岩构造判别。
    """
    ta = _safe_numeric(df, ta_col)
    yb = _safe_numeric(df, yb_col)
    mask = ta.notna() & yb.notna() & (yb > 0)

    labels = np.full(len(df), '未分类', dtype=object)
    ta_v = ta[mask].values
    yb_v = yb[mask].values
    idx = df.index[mask]

    for i, (t, yy) in enumerate(zip(ta_v, yb_v)):
        if t > 3:
            labels[idx[i]] = '板内'
        elif t > 0.5:
            labels[idx[i]] = '火山弧/同碰撞'
        else:
            labels[idx[i]] = '洋中脊'

    return {
        'Ta': ta_v,
        'Yb': yb_v,
        'labels': labels[mask],
        'mask': mask,
    }
