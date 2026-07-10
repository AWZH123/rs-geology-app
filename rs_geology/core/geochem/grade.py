# -*- coding: utf-8 -*-
"""品位分析。"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional


def grade_analysis(df: pd.DataFrame, grade_col: str,
                   group_col: Optional[str] = None) -> Dict:
    """
    对品位列做描述性统计。
    返回均值、标准差、变异系数、品位区间占比等。
    """
    if grade_col not in df.columns:
        raise ValueError(f"品位列 '{grade_col}' 不存在于数据中")
    grades = pd.to_numeric(df[grade_col], errors='coerce').dropna()
    if grades.empty:
        raise ValueError(f"品位列 '{grade_col}' 无有效数值")
    stats = {
        'count': int(grades.count()),
        'mean': float(grades.mean()),
        'std': float(grades.std()),
        'min': float(grades.min()),
        'max': float(grades.max()),
        'cv': float(grades.std() / (grades.mean() + 1e-12)),
        'median': float(grades.median()),
    }

    if group_col and group_col in df.columns:
        grouped = df.groupby(group_col)[grade_col].agg(['count', 'mean', 'std', 'min', 'max'])
        stats['by_group'] = grouped.to_dict(orient='index')

    # 常用品位分级
    q1, q2, q3 = grades.quantile([0.25, 0.5, 0.75])
    stats['quartiles'] = {'Q1': q1, 'Q2': q2, 'Q3': q3}
    return stats
