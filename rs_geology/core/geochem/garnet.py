# -*- coding: utf-8 -*-
"""石榴石端元三角图计算。"""

import numpy as np
import pandas as pd
from typing import Dict, Optional


def garnet_endmembers(df: pd.DataFrame,
                      feo_col: str = 'FeO', mgo_col: str = 'MgO',
                      cao_col: str = 'CaO', al2o3_col: str = 'Al2O3',
                      mno_col: Optional[str] = None,
                      cr2o3_col: Optional[str] = None) -> Dict:
    """
    计算石榴石端元：
      铁铝榴石 Alm = Fe/(Fe+Mg+Ca+Mn)
      镁铝榴石 Prp = Mg/(Fe+Mg+Ca+Mn)
      钙铝榴石 Grs = Ca/(Fe+Mg+Ca+Mn)
      锰铝榴石 Sps = Mn/(...) (可选)
      铬铝榴石 Uvr = Cr/(...) (可选)
    """
    feo = pd.to_numeric(df[feo_col], errors='coerce').fillna(0)
    mgo = pd.to_numeric(df[mgo_col], errors='coerce').fillna(0)
    cao = pd.to_numeric(df[cao_col], errors='coerce').fillna(0)
    mno = pd.to_numeric(df[mno_col], errors='coerce').fillna(0) if mno_col else pd.Series(0, index=df.index)
    cr2o3 = pd.to_numeric(df[cr2o3_col], errors='coerce').fillna(0) if cr2o3_col else pd.Series(0, index=df.index)

    total = feo + mgo + cao + mno + cr2o3
    total = total.replace(0, np.nan)

    return {
        'Alm': (feo / total * 100).values,
        'Prp': (mgo / total * 100).values,
        'Grs': (cao / total * 100).values,
        'Sps': (mno / total * 100).values if mno_col else None,
        'Uvr': (cr2o3 / total * 100).values if cr2o3_col else None,
    }


def garnet_triangle_plot(df: pd.DataFrame,
                         feo_col: str = 'FeO', mgo_col: str = 'MgO',
                         cao_col: str = 'CaO', **kwargs) -> Dict:
    """返回石榴石三角图数据。"""
    end = garnet_endmembers(df, feo_col, mgo_col, cao_col, **kwargs)
    return {
        'Alm': end['Alm'],
        'Prp': end['Prp'],
        'Grs': end['Grs'],
        'label': '石榴石 Alm-Prp-Grs',
    }
