# -*- coding: utf-8 -*-
"""统一数据加载分派器：按扩展名 / 目录自动选择加载方式。

让导师给的各类数据（多波段栅格、Excel/CSV 化探表、shp/geojson 矢量、数据目录）
都可以通过同一个入口 `load_dataset(path)` 接入，失败时给出清晰可读的错误。
"""

from pathlib import Path
from typing import Any, Tuple, Union

from .errors import DataLoadError
from .geochem_io import load_geochem_table
from .vector_io import read_vector

RASTER_EXTS = {'.tif', '.tiff', '.img', '.dat', '.bil', '.hdr'}
TABLE_EXTS = {'.csv', '.txt', '.xlsx', '.xls', '.xlsm'}
VECTOR_EXTS = {'.shp', '.geojson', '.json', '.gpkg', '.kml'}


def load_dataset(path: Union[str, Path]) -> Tuple[Any, str, dict]:
    """按类型自动分派加载，返回 (data, kind, meta)。

    kind 取值：
      'raster' -> RemoteSensingData
      'table'  -> (df, x_col, y_col, value_cols)
      'vector' -> GeoDataFrame
    目录       -> RemoteSensingData.from_folder
    """
    path = Path(path)
    if path.is_dir():
        from .rs_data import RemoteSensingData
        rs = RemoteSensingData.from_folder(path)
        return rs, 'raster', {'source': 'folder', 'bands': rs.names}
    if not path.exists():
        raise DataLoadError(f"路径不存在: {path}")

    suffix = path.suffix.lower()
    if suffix in RASTER_EXTS:
        from .rs_data import RemoteSensingData
        if suffix == '.hdr':
            rs = RemoteSensingData.from_envi(path)
        elif suffix == '.dat':
            hdr = path.with_suffix('.hdr')
            rs = RemoteSensingData.from_envi(hdr) if hdr.exists() \
                else RemoteSensingData.from_multiband_file(path)
        else:
            rs = RemoteSensingData.from_multiband_file(path)
        return rs, 'raster', {'source': 'file', 'bands': rs.names}
    if suffix in TABLE_EXTS:
        df, x_col, y_col, value_cols = load_geochem_table(path)
        return (df, x_col, y_col, value_cols), 'table', {
            'rows': len(df), 'cols': list(df.columns),
            'x_col': x_col, 'y_col': y_col, 'value_cols': value_cols}
    if suffix in VECTOR_EXTS:
        gdf = read_vector(path)
        return gdf, 'vector', {'rows': len(gdf), 'cols': list(gdf.columns)}
    raise DataLoadError(f"无法识别的文件类型: {suffix}（支持栅格 {sorted(RASTER_EXTS)} / "
                        f"表格 {sorted(TABLE_EXTS)} / 矢量 {sorted(VECTOR_EXTS)}）")


def describe_dataset(path: Union[str, Path]) -> str:
    """返回数据摘要文字，加载失败时返回可读的错误说明。"""
    try:
        data, kind, meta = load_dataset(path)
    except DataLoadError as e:
        return f"加载失败: {e}"
    lines = [f"类型: {kind}"]
    for k, v in meta.items():
        lines.append(f"  {k}: {v}")
    return "\n".join(lines)
