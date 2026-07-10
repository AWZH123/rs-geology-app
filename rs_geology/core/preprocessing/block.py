# -*- coding: utf-8 -*-
"""分块读取工具，用于处理大图像。"""

import numpy as np
from typing import Iterator, Tuple


def block_windows(shape: Tuple[int, int], block_size: int = 1024,
                  overlap: int = 0) -> Iterator[Tuple[Tuple[int, int, int, int], Tuple[int, int, int, int]]]:
    """
    生成图像分块窗口。
    返回 (row_start, row_end, col_start, col_end) 元组。
    overlap: 块间重叠像元数。
    """
    rows, cols = shape
    step = block_size - overlap
    for r0 in range(0, rows, step):
        for c0 in range(0, cols, step):
            r1 = min(r0 + block_size, rows)
            c1 = min(c0 + block_size, cols)
            yield (r0, r1, c0, c1)


def read_blocks(rs_data, names=None, block_size: int = 1024, overlap: int = 0):
    """按块读取 RemoteSensingData 的多个波段。"""
    names = names or rs_data.names
    for window in block_windows(rs_data.shape, block_size, overlap):
        r0, r1, c0, c1 = window
        block = np.stack([rs_data.bands[n][r0:r1, c0:c1] for n in names], axis=0)
        yield window, block
