# -*- coding: utf-8 -*-
"""Harker 变异图和 AFM 图。"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional


def harker_diagram(df: pd.DataFrame, x_col: str = 'SiO2', y_cols: List[str] = None,
                   group_col: Optional[str] = None) -> Dict:
    """
    生成 Harker 变异图数据。
    返回 {'x': ..., 'y_series': {col: {'y':..., 'group':...}}}
    """
    if y_cols is None:
        y_cols = ['Al2O3', 'Fe2O3', 'MgO', 'CaO', 'Na2O', 'K2O', 'TiO2']

    result = {'x_col': x_col, 'y_series': {}}
    x = pd.to_numeric(df[x_col], errors='coerce')

    for col in y_cols:
        if col not in df.columns:
            continue
        y = pd.to_numeric(df[col], errors='coerce')
        mask = x.notna() & y.notna()
        series = {
            'x': x[mask].values,
            'y': y[mask].values,
            'label': col,
        }
        if group_col and group_col in df.columns:
            series['group'] = df.loc[mask, group_col].values
        result['y_series'][col] = series
    return result


def afm_diagram(df: pd.DataFrame,
                feo_col: str = 'FeO',
                mgo_col: str = 'MgO',
                na2o_k2o_col: str = 'Na2O+K2O',
                na2o_col: Optional[str] = 'Na2O',
                k2o_col: Optional[str] = 'K2O') -> Dict:
    """
    生成 AFM 图解数据（Tholeiitic vs Calc-alkaline）。
    需要 F = FeO, M = MgO, A = Na2O+K2O（全部重算为100%）。
    """
    if na2o_k2o_col not in df.columns and (na2o_col in df.columns and k2o_col in df.columns):
        df = df.copy()
        df[na2o_k2o_col] = pd.to_numeric(df[na2o_col], errors='coerce').fillna(0) + \
                           pd.to_numeric(df[k2o_col], errors='coerce').fillna(0)

    feo = pd.to_numeric(df[feo_col], errors='coerce')
    mgo = pd.to_numeric(df[mgo_col], errors='coerce')
    alk = pd.to_numeric(df[na2o_k2o_col], errors='coerce')

    mask = feo.notna() & mgo.notna() & alk.notna()
    feo, mgo, alk = feo[mask], mgo[mask], alk[mask]
    total = feo + mgo + alk

    F = feo / total * 100
    M = mgo / total * 100
    A = alk / total * 100

    return {'F': F.values, 'M': M.values, 'A': A.values}
