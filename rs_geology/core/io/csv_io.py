# -*- coding: utf-8 -*-
"""CSV/Excel 加载工具。"""

import pandas as pd
import logging
from pathlib import Path
from typing import Union

logger = logging.getLogger('rs_geology')


def load_csv(path: Union[str, Path], **kwargs) -> pd.DataFrame:
    path = Path(path)
    encodings = ['utf-8-sig', 'utf-8', 'gbk', 'gb2312']
    for enc in encodings:
        try:
            return pd.read_csv(path, encoding=enc, **kwargs)
        except UnicodeDecodeError:
            continue
    return pd.read_csv(path, encoding='utf-8-sig', **kwargs)


def load_excel(path: Union[str, Path], **kwargs) -> pd.DataFrame:
    return pd.read_excel(path, **kwargs)


def save_csv(df: pd.DataFrame, path: Union[str, Path], **kwargs):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, encoding='utf-8-sig', index=False, **kwargs)
    logger.info(f"保存 CSV: {path}")
