# -*- coding: utf-8 -*-
"""化探 / 地球化学表格 IO 与便捷转换。

课题场景：导师常给一张 Excel/CSV 化探数据表（含坐标与多元素含量），
需要快速读入、识别坐标与元素列、转为点图层并插值成异常图。
本模块统一这些便捷通道，并对编码 / 分隔符 / 多 sheet 做容错。
"""

import logging
from pathlib import Path
from typing import List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from .errors import DataLoadError

logger = logging.getLogger('rs_geology')

# 坐标列候选（大小写不敏感，包含匹配）
_X_HINTS = ['x', 'lon', 'lng', '经度', '东', 'east', 'x_coord', '坐标x', 'x坐标', 'long']
_Y_HINTS = ['y', 'lat', '纬度', '北', 'north', 'y_coord', '坐标y', 'y坐标', 'latit']
# 非元素 / 应排除的列名（大小写不敏感，包含匹配）
_NON_ELEMENT_HINTS = ['id', '编号', '样号', '名称', 'name', 'note', '备注', 'type', '类型',
                      'label', '标签', 'rock', '岩性', 'group', '组', 'remark', '注释']


def _norm(s: str) -> str:
    return str(s).strip().lower()


def detect_coordinate_columns(df: pd.DataFrame) -> Tuple[Optional[str], Optional[str]]:
    """识别 x / y 坐标列，未识别返回 (None, None)。"""
    x_col = y_col = None
    for c in df.columns:
        n = _norm(c)
        if x_col is None and any(h in n for h in _X_HINTS):
            x_col = c
        if y_col is None and any(h in n for h in _Y_HINTS):
            y_col = c
    return x_col, y_col


def detect_value_columns(df: pd.DataFrame,
                         x_col: Optional[str] = None,
                         y_col: Optional[str] = None) -> List[str]:
    """识别数值型元素 / 指标列（排除坐标与非元素列）。"""
    exclude = {x_col, y_col}
    vals = []
    for c in df.columns:
        if c in exclude:
            continue
        n = _norm(c)
        if any(h in n for h in _NON_ELEMENT_HINTS):
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            vals.append(c)
    return vals


def load_geochem_table(path: Union[str, Path],
                       sheet: Optional[str] = None,
                       **kwargs) -> Tuple[pd.DataFrame, Optional[str], Optional[str], List[str]]:
    """加载化探 / 地球化学表格，返回 (df, x_col, y_col, value_cols)。

    - Excel：默认读第一个 sheet；多 sheet 且未指定时给出告警并取首个。
    - CSV/TXT：自动回退编码（utf-8-sig/utf-8/gbk/gb2312）并探测分隔符。
    """
    path = Path(path)
    if not path.exists():
        raise DataLoadError(f"文件不存在: {path}")

    suffix = path.suffix.lower()
    if suffix in ('.xlsx', '.xls', '.xlsm'):
        if sheet is not None:
            df = pd.read_excel(path, sheet_name=sheet, **kwargs)
        else:
            xls = pd.ExcelFile(path)
            if len(xls.sheet_names) > 1:
                logger.warning(f"检测到多个 sheet: {xls.sheet_names}，默认使用第一个 '{xls.sheet_names[0]}'")
            df = pd.read_excel(path, sheet_name=0, **kwargs)
    elif suffix in ('.csv', '.txt', '.dat'):
        df = _read_text_table(path, **kwargs)
    else:
        raise DataLoadError(f"不支持的表格扩展名: {suffix}（支持 csv/txt/xlsx/xls）")

    df = df.loc[:, ~df.columns.duplicated()]
    x_col, y_col = detect_coordinate_columns(df)
    value_cols = detect_value_columns(df, x_col, y_col)
    if x_col is None or y_col is None:
        logger.warning(f"未自动识别到坐标列，请确认表中是否含 X/Y 或 经度/纬度 列（当前列: {list(df.columns)}）")
    if not value_cols:
        logger.warning(f"未自动识别到数值元素列（当前列: {list(df.columns)}）")
    return df, x_col, y_col, value_cols


def _read_text_table(path: Path, **kwargs) -> pd.DataFrame:
    encodings = ['utf-8-sig', 'utf-8', 'gbk', 'gb2312']
    separators = [',', '\t', ';', r'\s+']
    last_err = None
    for enc in encodings:
        try:
            text = path.read_text(encoding=enc, errors='strict')
        except UnicodeDecodeError:
            continue
        first = text.splitlines()[0] if text else ''
        sep = ','
        has_ws = len(first.split()) > max(len(first.split(',')), len(first.split('\t')))
        for s in separators:
            if s == r'\s+':
                if has_ws:
                    sep = r'\s+'
            elif s in first:
                sep = s
                break
        try:
            df = pd.read_csv(path, encoding=enc, sep=sep, engine='python', **kwargs)
            if df.shape[1] >= 1 and df.shape[0] >= 1:
                return df
        except Exception as e:  # noqa
            last_err = e
    raise DataLoadError(f"无法解析文本表格（编码/分隔符）: {path} | {last_err}")


def table_to_points_gdf(df: pd.DataFrame, x_col: str, y_col: str,
                        value_cols: Optional[List[str]] = None,
                        crs: Optional[Union[str, int]] = None):
    """把化探表转为点 GeoDataFrame（保留数值列）。"""
    try:
        import geopandas as gpd
        from shapely.geometry import Point
    except ImportError:
        raise ImportError("需要 geopandas/shapely: pip install geopandas shapely")

    if x_col not in df.columns or y_col not in df.columns:
        raise DataLoadError(f"坐标列缺失: x='{x_col}', y='{y_col}'（表列: {list(df.columns)}）")
    keep = [c for c in [x_col, y_col] + (value_cols or []) if c in df.columns]
    sub = df[keep].copy().apply(pd.to_numeric, errors='coerce')
    sub = sub.dropna(subset=[x_col, y_col])
    if sub.empty:
        raise DataLoadError("有效坐标点为空（检查坐标列是否含非数值）")
    geom = [Point(xy) for xy in zip(sub[x_col], sub[y_col])]
    gdf = gpd.GeoDataFrame(sub, geometry=geom, crs=crs)
    return gdf
