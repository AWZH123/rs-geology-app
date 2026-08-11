# -*- coding: utf-8 -*-
"""IO 通用异常。"""
class DataLoadError(Exception):
    """数据加载 / 识别失败（给出清晰可读的错误原因，而非底层 Traceback）。"""
