# -*- coding: utf-8 -*-
"""稀土元素配分模式与参数计算。"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional


# 常用球粒陨石标准化值
CHONDRITE_BOYNTON_1984 = {
    'La': 0.329, 'Ce': 0.865, 'Pr': 0.130, 'Nd': 0.630,
    'Sm': 0.203, 'Eu': 0.077, 'Gd': 0.276, 'Tb': 0.054,
    'Dy': 0.343, 'Ho': 0.079, 'Er': 0.225, 'Tm': 0.034,
    'Yb': 0.220, 'Lu': 0.034,
}

CHONDRITE_MCDONOUGH_SUN_1995 = {
    'La': 0.237, 'Ce': 0.613, 'Pr': 0.0928, 'Nd': 0.457,
    'Sm': 0.148, 'Eu': 0.0563, 'Gd': 0.199, 'Tb': 0.0361,
    'Dy': 0.242, 'Ho': 0.0556, 'Er': 0.158, 'Tm': 0.0243,
    'Yb': 0.162, 'Lu': 0.0244,
}

CHONDRITE_TAYLOR_MCLENNAN_1985 = {
    'La': 0.28, 'Ce': 0.77, 'Pr': 0.112, 'Nd': 0.54,
    'Sm': 0.18, 'Eu': 0.067, 'Gd': 0.267, 'Tb': 0.049,
    'Dy': 0.325, 'Ho': 0.073, 'Er': 0.21, 'Tm': 0.032,
    'Yb': 0.208, 'Lu': 0.034,
}

REE_STANDARDIZATIONS = {
    'Boynton 1984': CHONDRITE_BOYNTON_1984,
    'McDonough & Sun 1995': CHONDRITE_MCDONOUGH_SUN_1995,
    'Taylor & McLennan 1985': CHONDRITE_TAYLOR_MCLENNAN_1985,
}

REE_ORDER = ['La', 'Ce', 'Pr', 'Nd', 'Sm', 'Eu', 'Gd', 'Tb', 'Dy', 'Ho', 'Er', 'Tm', 'Yb', 'Lu']


def ree_pattern(df: pd.DataFrame, std_name: str = 'Boynton 1984',
                ree_cols: Optional[List[str]] = None) -> Dict:
    """
    计算稀土元素配分模式。
    返回标准化后的值和原始值。
    """
    std = REE_STANDARDIZATIONS.get(std_name, CHONDRITE_BOYNTON_1984)
    if ree_cols is None:
        ree_cols = [c for c in REE_ORDER if c in df.columns]

    elements = [c for c in REE_ORDER if c in ree_cols]
    raw = df[[c for c in elements if c in df.columns]].apply(pd.to_numeric, errors='coerce')

    normalized = raw.copy()
    for elem in elements:
        if elem in normalized.columns:
            normalized[elem] = normalized[elem] / std[elem]

    return {
        'elements': elements,
        'raw': raw.values,
        'normalized': normalized.values,
        'standard': std_name,
        'standard_values': {e: std[e] for e in elements},
    }


def ree_parameters(df: pd.DataFrame, std_name: str = 'Boynton 1984') -> Dict:
    """
    计算稀土元素特征参数。
    """
    std = REE_STANDARDIZATIONS.get(std_name, CHONDRITE_BOYNTON_1984)
    result = {}

    ree_present = [e for e in REE_ORDER if e in df.columns]
    raw = df[ree_present].apply(pd.to_numeric, errors='coerce')

    # 稀土总量
    result['SigmaREE'] = raw.sum(axis=1).values

    # LREE/HREE
    lree = [e for e in ['La', 'Ce', 'Pr', 'Nd', 'Sm', 'Eu'] if e in ree_present]
    hree = [e for e in ['Gd', 'Tb', 'Dy', 'Ho', 'Er', 'Tm', 'Yb', 'Lu'] if e in ree_present]
    result['LREE'] = raw[lree].sum(axis=1).values if lree else np.full(len(df), np.nan)
    result['HREE'] = raw[hree].sum(axis=1).values if hree else np.full(len(df), np.nan)
    result['LREE_HREE'] = result['LREE'] / (result['HREE'] + 1e-12)

    # δEu, δCe
    if 'Eu' in ree_present and 'Sm' in ree_present and 'Gd' in ree_present:
        result['delta_Eu'] = (raw['Eu'] / std['Eu']) / \
                             np.sqrt((raw['Sm'] / std['Sm']) * (raw['Gd'] / std['Gd']))
    if 'Ce' in ree_present and 'La' in ree_present and 'Pr' in ree_present:
        result['delta_Ce'] = (raw['Ce'] / std['Ce']) / \
                             np.sqrt((raw['La'] / std['La']) * (raw['Pr'] / std['Pr']))

    # (La/Yb)N, (Gd/Yb)N
    if 'La' in ree_present and 'Yb' in ree_present:
        result['La_Yb_N'] = (raw['La'] / std['La']) / (raw['Yb'] / std['Yb'])
    if 'Gd' in ree_present and 'Yb' in ree_present:
        result['Gd_Yb_N'] = (raw['Gd'] / std['Gd']) / (raw['Yb'] / std['Yb'])

    return result


def eu_anomaly(df: pd.DataFrame, std_name: str = 'Boynton 1984') -> pd.Series:
    """
    计算 Eu 异常 (δEu)。
    δEu = (Eu/Sm*Gd)^0.5 标准化后的比值
    返回 pd.Series，需要 Sm、Eu、Gd 三列。
    """
    std = REE_STANDARDIZATIONS.get(std_name, CHONDRITE_BOYNTON_1984)
    required = ['Eu', 'Sm', 'Gd']
    if not all(c in df.columns for c in required):
        raise ValueError(f"计算 Eu 异常需要列: {required}")
    raw = df[required].apply(pd.to_numeric, errors='coerce')
    delta_eu = (raw['Eu'] / std['Eu']) / np.sqrt((raw['Sm'] / std['Sm']) * (raw['Gd'] / std['Gd']))
    return delta_eu


def ce_anomaly(df: pd.DataFrame, std_name: str = 'Boynton 1984') -> pd.Series:
    """
    计算 Ce 异常 (δCe)。
    需要 La、Ce、Pr 三列。
    """
    std = REE_STANDARDIZATIONS.get(std_name, CHONDRITE_BOYNTON_1984)
    required = ['Ce', 'La', 'Pr']
    if not all(c in df.columns for c in required):
        raise ValueError(f"计算 Ce 异常需要列: {required}")
    raw = df[required].apply(pd.to_numeric, errors='coerce')
    delta_ce = (raw['Ce'] / std['Ce']) / np.sqrt((raw['La'] / std['La']) * (raw['Pr'] / std['Pr']))
    return delta_ce
